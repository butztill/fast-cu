"""In-process libtesseract C API wrapper via ctypes (keeps LSTM weights resident in RAM).

Eliminates subprocess fork + model-reload overhead on every OCR call (~4-5x faster
cold OCR on Ryzen 5 9600X). Falls back gracefully if libtesseract.so.5 is missing.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np

from .quiet import ignored

_RIL_WORD = 3
_OEM_LSTM_ONLY = 1
_PSM_SPARSE_TEXT = 11
PSM_SINGLE_BLOCK = 6


@contextlib.contextmanager
def _one_openmp_thread(lib) -> Iterator[None]:
    """Keep Tesseract on the calling thread.

    Builds with OpenMP split tiny pieces of work over 4 threads that wait for each other by spinning: not faster
    on an idle machine, three times the CPU time, and minutes per picture when all cores are busy. Tesseract asks
    for its 4 threads explicitly, so only the nesting limit stops it. It is set per thread, hence around each call.
    """
    try:
        get_levels, set_levels = lib.omp_get_max_active_levels, lib.omp_set_max_active_levels
    except AttributeError:  # built without OpenMP
        yield
        return
    before = get_levels()
    set_levels(0)
    try:
        yield
    finally:
        set_levels(before)


class TessEngine:
    """Thread-safe persistent TessBaseAPI instance."""

    def __init__(self, lang: str = "deu") -> None:
        self._lang = lang
        self._lock = threading.Lock()
        self._lib: Any = None
        self._api: Any = None
        self._ready = False
        self._init_error: str | None = None
        self._load()

    def _load(self) -> None:
        for candidate in ("libtesseract.so.5", "libtesseract.so.5.0.5", "libtesseract.so"):
            try:
                lib = ctypes.CDLL(candidate)
                self._configure_lib(lib)
                api = lib.TessBaseAPICreate()
                if not api:
                    continue
                rc = lib.TessBaseAPIInit2(api, None, self._lang.encode("utf-8"), _OEM_LSTM_ONLY)
                if rc != 0:
                    lib.TessBaseAPIDelete(api)
                    self._init_error = f"TessBaseAPIInit2 failed (rc={rc}) for lang={self._lang}"
                    return
                lib.TessBaseAPISetPageSegMode(api, _PSM_SPARSE_TEXT)
                self._lib = lib
                self._api = api
                self._ready = True
                return
            except Exception as exc:
                self._init_error = str(exc)

    @staticmethod
    def _configure_lib(lib) -> None:
        lib.TessBaseAPICreate.restype = ctypes.c_void_p
        lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPIInit2.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.TessBaseAPIInit2.restype = ctypes.c_int
        lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPISetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.TessBaseAPIRecognize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.TessBaseAPIRecognize.restype = ctypes.c_int
        lib.TessBaseAPIGetIterator.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPIGetIterator.restype = ctypes.c_void_p
        lib.TessResultIteratorGetUTF8Text.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessResultIteratorGetUTF8Text.restype = ctypes.c_void_p
        lib.TessResultIteratorConfidence.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessResultIteratorConfidence.restype = ctypes.c_float
        lib.TessPageIteratorBoundingBox.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.TessPageIteratorBoundingBox.restype = ctypes.c_int
        lib.TessPageIteratorNext.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessPageIteratorNext.restype = ctypes.c_int
        lib.TessDeleteText.argtypes = [ctypes.c_void_p]
        lib.TessPageIteratorDelete.argtypes = [ctypes.c_void_p]

    @property
    def ready(self) -> bool:
        return self._ready

    def recognize_gray(
        self,
        gray: np.ndarray,
        min_conf: float = 20.0,
        coord_scale: float = 1.0,
        psm: int = _PSM_SPARSE_TEXT,
    ) -> list[tuple[str, int, int, int, int, float]]:
        if not self._ready:
            return []
        arr = np.ascontiguousarray(gray, dtype=np.uint8)
        h, w = arr.shape
        inv = 1.0 / coord_scale if coord_scale > 0 else 1.0
        results: list[tuple[str, int, int, int, int, float]] = []

        with self._lock:
            lib = self._lib
            api = self._api
            lib.TessBaseAPISetPageSegMode(api, psm)
            lib.TessBaseAPISetImage(api, arr.ctypes.data, w, h, 1, w)
            with _one_openmp_thread(lib):
                failed = lib.TessBaseAPIRecognize(api, None) != 0
            if failed:
                return []
            it = lib.TessBaseAPIGetIterator(api)
            if not it:
                return []
            try:
                x0 = ctypes.c_int()
                y0 = ctypes.c_int()
                x1 = ctypes.c_int()
                y1 = ctypes.c_int()
                while True:
                    conf = float(lib.TessResultIteratorConfidence(it, _RIL_WORD))
                    txt_ptr = lib.TessResultIteratorGetUTF8Text(it, _RIL_WORD)
                    if txt_ptr:
                        raw = ctypes.cast(txt_ptr, ctypes.c_char_p).value
                        lib.TessDeleteText(txt_ptr)
                        text = raw.decode("utf-8", errors="replace").strip() if raw else ""
                        if (
                            text
                            and conf >= min_conf
                            and lib.TessPageIteratorBoundingBox(
                                it, _RIL_WORD, ctypes.byref(x0), ctypes.byref(y0), ctypes.byref(x1), ctypes.byref(y1)
                            )
                        ):
                            bx = int(round(x0.value * inv))
                            by = int(round(y0.value * inv))
                            bw = max(1, int(round((x1.value - x0.value) * inv)))
                            bh = max(1, int(round((y1.value - y0.value) * inv)))
                            results.append((text, bx, by, bw, bh, conf))
                    if not lib.TessPageIteratorNext(it, _RIL_WORD):
                        break
            finally:
                lib.TessPageIteratorDelete(it)
        return results


_ENGINES: dict[str, TessEngine] = {}
_ENGINE_LOCK = threading.Lock()


def _cleanup_engines() -> None:
    with _ENGINE_LOCK:
        for eng in _ENGINES.values():
            if eng._ready and eng._lib and eng._api:
                try:
                    eng._lib.TessBaseAPIDelete(eng._api)
                except Exception:
                    ignored("free the Tesseract engine")
                eng._ready = False
        _ENGINES.clear()


atexit.register(_cleanup_engines)


def get_tess_engine(lang: str = "deu") -> TessEngine | None:
    """Return a cached in-process libtesseract engine for `lang`, or None if unavailable."""
    with _ENGINE_LOCK:
        eng = _ENGINES.get(lang)
        if eng is None:
            eng = TessEngine(lang=lang)
            _ENGINES[lang] = eng
        return eng if eng.ready else None
