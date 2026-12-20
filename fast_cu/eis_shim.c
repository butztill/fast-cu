/* Minimal zero-overhead libei-1.0 sender shim for fast-cu (Wayland EIS).
 *
 * Connects to an EIS fd obtained from org.freedesktop.portal.RemoteDesktop
 * (ConnectToEIS) and exposes single-call absolute pointer motion, button,
 * discrete scroll, and layout-accurate XKB keyboard typing without closed-loop
 * EV_REL warping or Klipper clipboard roundtrips.
 *
 * Build:
 *   cc -O2 -Wall -Wextra -shared -fPIC fast_cu/eis_shim.c -o fast_cu/libfast_cu_eis.so -lei -lxkbcommon
 */

#define _POSIX_C_SOURCE 200809L

#include <libei-1.0/libei.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <xkbcommon/xkbcommon.h>

#define FC_MAX_KEYS 1024
#define FC_EV_LEFTSHIFT 42
#define FC_EV_RIGHTALT 100
#define FC_EV_TAB 15
#define FC_EV_ENTER 28

struct fc_key_entry {
    uint32_t utf32;
    uint32_t evdev_code;
    uint8_t shift;
    uint8_t altgr;
};

struct fc_eis {
    pthread_mutex_t lock;
    struct ei *ei;
    struct ei_device *abs_ptr;
    struct ei_device *rel_ptr;
    struct ei_device *btn_dev;
    struct ei_device *scroll_dev;
    struct ei_device *kbd_dev;
    int abs_ready;
    int kbd_ready;
    int connected;
    int closed;
    uint32_t seq;
    struct fc_key_entry keys[FC_MAX_KEYS];
    int n_keys;
    uint32_t shift_code;
    uint32_t altgr_code;
};

static void sleep_ms(int ms) {
    if (ms <= 0) return;
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

static int find_key_entry(const struct fc_eis *c, uint32_t cp) {
    for (int i = 0; i < c->n_keys; i++) {
        if (c->keys[i].utf32 == cp) return i;
    }
    return -1;
}

static void add_key_entry(struct fc_eis *c, uint32_t cp, uint32_t evdev, uint8_t shift, uint8_t altgr) {
    if (cp == 0 || cp < 32 || cp == 127) return;
    if (c->n_keys >= FC_MAX_KEYS) return;
    if (find_key_entry(c, cp) >= 0) return;
    c->keys[c->n_keys].utf32 = cp;
    c->keys[c->n_keys].evdev_code = evdev;
    c->keys[c->n_keys].shift = shift;
    c->keys[c->n_keys].altgr = altgr;
    c->n_keys++;
}

static void load_xkb_keymap(struct fc_eis *c, struct ei_device *dev) {
    c->n_keys = 0;
    c->shift_code = FC_EV_LEFTSHIFT;
    c->altgr_code = FC_EV_RIGHTALT;

    struct ei_keymap *km = ei_device_keyboard_get_keymap(dev);
    if (!km || ei_keymap_get_type(km) != EI_KEYMAP_TYPE_XKB) return;

    int fd = ei_keymap_get_fd(km);
    size_t sz = ei_keymap_get_size(km);
    if (fd < 0 || sz == 0) return;

    char *map = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) return;

    struct xkb_context *ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    if (!ctx) {
        munmap(map, sz);
        return;
    }
    /* Copy into NUL-terminated buffer for xkb_keymap_new_from_string */
    char *buf = malloc(sz + 1);
    if (!buf) {
        xkb_context_unref(ctx);
        munmap(map, sz);
        return;
    }
    memcpy(buf, map, sz);
    buf[sz] = '\0';
    munmap(map, sz);

    struct xkb_keymap *xkm = xkb_keymap_new_from_string(
        ctx, buf, XKB_KEYMAP_FORMAT_TEXT_V1, XKB_KEYMAP_COMPILE_NO_FLAGS
    );
    free(buf);
    if (!xkm) {
        xkb_context_unref(ctx);
        return;
    }

    xkb_mod_index_t shift_idx = xkb_keymap_mod_get_index(xkm, XKB_MOD_NAME_SHIFT);
    xkb_mod_index_t mod5_idx = xkb_keymap_mod_get_index(xkm, "Mod5");

    xkb_keycode_t min_kc = xkb_keymap_min_keycode(xkm);
    xkb_keycode_t max_kc = xkb_keymap_max_keycode(xkm);

    /* Find Shift / ISO_Level3_Shift (AltGr) evdev codes from the active keymap */
    for (xkb_keycode_t kc = min_kc; kc <= max_kc; kc++) {
        if (kc < 8) continue;
        const xkb_keysym_t *syms = NULL;
        int n = xkb_keymap_key_get_syms_by_level(xkm, kc, 0, 0, &syms);
        if (n == 1 && syms) {
            if (syms[0] == XKB_KEY_Shift_L) c->shift_code = kc - 8;
            else if (syms[0] == XKB_KEY_ISO_Level3_Shift) c->altgr_code = kc - 8;
        }
    }

    /* Populate lookup table in priority order: plain -> Shift -> AltGr */
    for (int mode = 0; mode < 3; mode++) {
        xkb_mod_mask_t mods = 0;
        uint8_t want_shift = 0, want_altgr = 0;
        if (mode == 1) {
            if (shift_idx == XKB_MOD_INVALID) continue;
            mods = (1u << shift_idx);
            want_shift = 1;
        } else if (mode == 2) {
            if (mod5_idx == XKB_MOD_INVALID) continue;
            mods = (1u << mod5_idx);
            want_altgr = 1;
        }
        struct xkb_state *st = xkb_state_new(xkm);
        if (!st) continue;
        xkb_state_update_mask(st, mods, 0, 0, 0, 0, 0);
        for (xkb_keycode_t kc = min_kc; kc <= max_kc; kc++) {
            if (kc < 8) continue;
            uint32_t evdev = kc - 8;
            /* Skip keypad scancodes so DE/US '/' '*' '-' '+' digits always hit the main block */
            if (evdev == 55 || (evdev >= 71 && evdev <= 83) || evdev == 96 || evdev == 98) continue;
            xkb_keysym_t sym = xkb_state_key_get_one_sym(st, kc);
            if (sym == XKB_KEY_NoSymbol) continue;
            uint32_t cp = xkb_keysym_to_utf32(sym);
            if (cp >= 32 && cp != 127) {
                add_key_entry(c, cp, evdev, want_shift, want_altgr);
            }
        }
        xkb_state_unref(st);
    }

    xkb_keymap_unref(xkm);
    xkb_context_unref(ctx);
}

static void pump_events(struct fc_eis *c) {
    ei_dispatch(c->ei);
    struct ei_event *ev;
    while ((ev = ei_get_event(c->ei)) != NULL) {
        enum ei_event_type t = ei_event_get_type(ev);
        if (t == EI_EVENT_CONNECT) {
            c->connected = 1;
        } else if (t == EI_EVENT_DISCONNECT) {
            c->connected = 0;
            c->closed = 1;
            c->abs_ready = 0;
            c->kbd_ready = 0;
        } else if (t == EI_EVENT_SEAT_ADDED) {
            struct ei_seat *seat = ei_event_get_seat(ev);
            ei_seat_bind_capabilities(
                seat,
                EI_DEVICE_CAP_POINTER,
                EI_DEVICE_CAP_POINTER_ABSOLUTE,
                EI_DEVICE_CAP_KEYBOARD,
                EI_DEVICE_CAP_BUTTON,
                EI_DEVICE_CAP_SCROLL,
                NULL
            );
        } else if (t == EI_EVENT_DEVICE_ADDED) {
            struct ei_device *dev = ei_event_get_device(ev);
            if (!c->abs_ptr && ei_device_has_capability(dev, EI_DEVICE_CAP_POINTER_ABSOLUTE)) {
                c->abs_ptr = ei_device_ref(dev);
                if (ei_device_has_capability(dev, EI_DEVICE_CAP_BUTTON)) {
                    if (c->btn_dev) ei_device_unref(c->btn_dev);
                    c->btn_dev = ei_device_ref(dev);
                }
                if (ei_device_has_capability(dev, EI_DEVICE_CAP_SCROLL)) {
                    if (c->scroll_dev) ei_device_unref(c->scroll_dev);
                    c->scroll_dev = ei_device_ref(dev);
                }
            }
            if (!c->rel_ptr && ei_device_has_capability(dev, EI_DEVICE_CAP_POINTER)) {
                c->rel_ptr = ei_device_ref(dev);
            }
            if (!c->btn_dev && ei_device_has_capability(dev, EI_DEVICE_CAP_BUTTON)) {
                c->btn_dev = ei_device_ref(dev);
            }
            if (!c->scroll_dev && ei_device_has_capability(dev, EI_DEVICE_CAP_SCROLL)) {
                c->scroll_dev = ei_device_ref(dev);
            }
            if (!c->kbd_dev && ei_device_has_capability(dev, EI_DEVICE_CAP_KEYBOARD)) {
                c->kbd_dev = ei_device_ref(dev);
                load_xkb_keymap(c, dev);
            }
        } else if (t == EI_EVENT_DEVICE_RESUMED) {
            struct ei_device *dev = ei_event_get_device(ev);
            ei_device_start_emulating(dev, ++c->seq);
            if (dev == c->abs_ptr) c->abs_ready = 1;
            if (dev == c->kbd_dev && c->n_keys > 0) c->kbd_ready = 1;
        } else if (t == EI_EVENT_DEVICE_PAUSED) {
            struct ei_device *dev = ei_event_get_device(ev);
            if (dev == c->abs_ptr) c->abs_ready = 0;
            if (dev == c->kbd_dev) c->kbd_ready = 0;
        } else if (t == EI_EVENT_DEVICE_REMOVED) {
            struct ei_device *dev = ei_event_get_device(ev);
            if (dev == c->abs_ptr) {
                ei_device_unref(c->abs_ptr);
                c->abs_ptr = NULL;
                c->abs_ready = 0;
            }
            if (dev == c->rel_ptr) {
                ei_device_unref(c->rel_ptr);
                c->rel_ptr = NULL;
            }
            if (dev == c->btn_dev) {
                ei_device_unref(c->btn_dev);
                c->btn_dev = NULL;
            }
            if (dev == c->scroll_dev) {
                ei_device_unref(c->scroll_dev);
                c->scroll_dev = NULL;
            }
            if (dev == c->kbd_dev) {
                ei_device_unref(c->kbd_dev);
                c->kbd_dev = NULL;
                c->kbd_ready = 0;
                c->n_keys = 0;
            }
        }
        ei_event_unref(ev);
    }
}

struct fc_eis *fc_eis_open_fd(int eis_fd, int timeout_ms) {
    if (eis_fd < 0) return NULL;
    struct fc_eis *c = calloc(1, sizeof(*c));
    if (!c) {
        close(eis_fd);
        return NULL;
    }
    pthread_mutex_init(&c->lock, NULL);

    c->ei = ei_new_sender(NULL);
    if (!c->ei) {
        pthread_mutex_destroy(&c->lock);
        close(eis_fd);
        free(c);
        return NULL;
    }
    ei_configure_name(c->ei, "fast-cu");
    if (ei_setup_backend_fd(c->ei, eis_fd) != 0) {
        /* libei takes ownership of eis_fd and closes it during teardown; do not double-close */
        ei_unref(c->ei);
        pthread_mutex_destroy(&c->lock);
        free(c);
        return NULL;
    }

    int fd = ei_get_fd(c->ei);
    int limit = timeout_ms > 0 ? timeout_ms : 2000;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (!c->closed && !(c->abs_ready && c->kbd_ready)) {
        pump_events(c);
        if (c->closed) break;
        if (c->abs_ready && c->kbd_ready) break;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed_ms = (now.tv_sec - t0.tv_sec) * 1000L + (now.tv_nsec - t0.tv_nsec) / 1000000L;
        if (elapsed_ms >= limit) break;
        /* Once abs_ready is up, give kbd up to 250ms extra to arrive */
        if (c->abs_ready && elapsed_ms >= 250) break;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int rc = poll(&pfd, 1, 25);
        if (rc > 0) pump_events(c);
    }
    return c;
}

int fc_eis_ready(struct fc_eis *c) {
    if (!c) return 0;
    pthread_mutex_lock(&c->lock);
    pump_events(c);
    int ok = (!c->closed && c->connected && c->abs_ptr && c->abs_ready) ? 1 : 0;
    pthread_mutex_unlock(&c->lock);
    return ok;
}

int fc_eis_kbd_ready(struct fc_eis *c) {
    if (!c) return 0;
    pthread_mutex_lock(&c->lock);
    pump_events(c);
    int ok = (!c->closed && c->connected && c->kbd_dev && c->kbd_ready && c->n_keys > 0) ? 1 : 0;
    pthread_mutex_unlock(&c->lock);
    return ok;
}

int fc_eis_move_abs(struct fc_eis *c, double x, double y) {
    if (!c) return -1;
    pthread_mutex_lock(&c->lock);
    if (c->closed || !c->abs_ptr || !c->abs_ready) {
        pump_events(c);
        if (c->closed || !c->abs_ptr || !c->abs_ready) {
            pthread_mutex_unlock(&c->lock);
            return -1;
        }
    }
    ei_device_pointer_motion_absolute(c->abs_ptr, x, y);
    ei_device_frame(c->abs_ptr, ei_now(c->ei));
    pthread_mutex_unlock(&c->lock);
    return 0;
}

int fc_eis_button(struct fc_eis *c, uint32_t btn_code, int down) {
    if (!c) return -1;
    pthread_mutex_lock(&c->lock);
    struct ei_device *dev = c->btn_dev ? c->btn_dev : c->abs_ptr;
    if (c->closed || !dev) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }
    ei_device_button_button(dev, btn_code, down != 0);
    ei_device_frame(dev, ei_now(c->ei));
    pthread_mutex_unlock(&c->lock);
    return 0;
}

int fc_eis_key(struct fc_eis *c, uint32_t evdev_code, int down) {
    if (!c) return -1;
    pthread_mutex_lock(&c->lock);
    if (c->closed || !c->kbd_dev || !c->kbd_ready) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }
    ei_device_keyboard_key(c->kbd_dev, evdev_code, down != 0);
    ei_device_frame(c->kbd_dev, ei_now(c->ei));
    pthread_mutex_unlock(&c->lock);
    return 0;
}

int fc_eis_move_and_click(struct fc_eis *c, double x, double y, uint32_t btn_code, int count, int hold_ms, int gap_ms) {
    if (!c) return -1;
    pthread_mutex_lock(&c->lock);
    if (c->closed || !c->abs_ptr || !c->abs_ready) {
        pump_events(c);
        if (c->closed || !c->abs_ptr || !c->abs_ready) {
            pthread_mutex_unlock(&c->lock);
            return -1;
        }
    }
    struct ei_device *bdev = c->btn_dev ? c->btn_dev : c->abs_ptr;
    ei_device_pointer_motion_absolute(c->abs_ptr, x, y);
    ei_device_frame(c->abs_ptr, ei_now(c->ei));
    int n = count < 1 ? 1 : (count > 10 ? 10 : count);
    for (int i = 0; i < n; i++) {
        ei_device_button_button(bdev, btn_code, true);
        ei_device_frame(bdev, ei_now(c->ei));
        sleep_ms(hold_ms);
        ei_device_button_button(bdev, btn_code, false);
        ei_device_frame(bdev, ei_now(c->ei));
        if (i + 1 < n) sleep_ms(gap_ms);
    }
    pthread_mutex_unlock(&c->lock);
    return 0;
}

int fc_eis_scroll_discrete(struct fc_eis *c, int32_t dx, int32_t dy) {
    if (!c) return -1;
    pthread_mutex_lock(&c->lock);
    struct ei_device *dev = c->scroll_dev ? c->scroll_dev : c->abs_ptr;
    if (c->closed || !dev) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }
    /* libei discrete scroll: 120 = 1 wheel notch */
    ei_device_scroll_discrete(dev, dx * 120, -dy * 120);
    ei_device_frame(dev, ei_now(c->ei));
    pthread_mutex_unlock(&c->lock);
    return 0;
}

int fc_eis_type_utf32(struct fc_eis *c, const uint32_t *cps, int count) {
    if (!c || !cps || count <= 0) return -1;
    pthread_mutex_lock(&c->lock);
    if (c->closed || !c->kbd_dev || !c->kbd_ready || c->n_keys <= 0) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }
    /* Pre-validate every codepoint so we never type a partial string on unmapped chars */
    for (int i = 0; i < count; i++) {
        uint32_t cp = cps[i];
        if (cp == '\t' || cp == '\n') continue;
        if (find_key_entry(c, cp) < 0) {
            pthread_mutex_unlock(&c->lock);
            return -2;
        }
    }
    struct ei_device *kdev = c->kbd_dev;
    for (int i = 0; i < count; i++) {
        uint32_t cp = cps[i];
        if (cp == '\t' || cp == '\n') {
            uint32_t kc = (cp == '\t') ? FC_EV_TAB : FC_EV_ENTER;
            ei_device_keyboard_key(kdev, kc, true);
            ei_device_frame(kdev, ei_now(c->ei));
            ei_device_keyboard_key(kdev, kc, false);
            ei_device_frame(kdev, ei_now(c->ei));
            continue;
        }
        int idx = find_key_entry(c, cp);
        struct fc_key_entry ke = c->keys[idx];
        if (ke.shift) {
            ei_device_keyboard_key(kdev, c->shift_code, true);
            ei_device_frame(kdev, ei_now(c->ei));
        }
        if (ke.altgr) {
            ei_device_keyboard_key(kdev, c->altgr_code, true);
            ei_device_frame(kdev, ei_now(c->ei));
        }
        ei_device_keyboard_key(kdev, ke.evdev_code, true);
        ei_device_frame(kdev, ei_now(c->ei));
        ei_device_keyboard_key(kdev, ke.evdev_code, false);
        ei_device_frame(kdev, ei_now(c->ei));
        if (ke.altgr) {
            ei_device_keyboard_key(kdev, c->altgr_code, false);
            ei_device_frame(kdev, ei_now(c->ei));
        }
        if (ke.shift) {
            ei_device_keyboard_key(kdev, c->shift_code, false);
            ei_device_frame(kdev, ei_now(c->ei));
        }
    }
    pthread_mutex_unlock(&c->lock);
    return 0;
}

void fc_eis_close(struct fc_eis *c) {
    if (!c) return;
    pthread_mutex_lock(&c->lock);
    if (c->abs_ptr) ei_device_unref(c->abs_ptr);
    if (c->rel_ptr) ei_device_unref(c->rel_ptr);
    if (c->btn_dev) ei_device_unref(c->btn_dev);
    if (c->scroll_dev) ei_device_unref(c->scroll_dev);
    if (c->kbd_dev) ei_device_unref(c->kbd_dev);
    if (c->ei) ei_unref(c->ei);
    c->closed = 1;
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_destroy(&c->lock);
    free(c);
}
