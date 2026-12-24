"""Real buttons, boxes and fields of the active program, for cu_goal: exact names, places and on/off states instead of guesses from pixels."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_SWITCHES = {"check box", "toggle button", "switch", "check menu item", "radio button", "radio menu item"}
_FIELDS = {"entry", "text", "password text", "spin button", "combo box"}
_CLICKABLE = (
    _SWITCHES
    | _FIELDS
    | {"push button", "button", "push button menu", "menu item", "menu", "link", "page tab", "list item", "tree item", "slider"}
)
_NEAR = 16  # small models miss by about this many pixels
_CLEARER = 8  # the next control must be this much farther away
_NEXT_ROW = 60
_ONE_LINE = 60  # higher controls hold several things, such as an open list
_LABEL_REACH = 150  # from the middle of a label to its field
_MAX_LISTED = 12
_BESIDE_KEY = 130  # from the middle of one calculator key to the next
_OPERATORS = "+-×÷"
# Calculators show a sign on the key but call it by a word, in the language of the desktop.
_SPOKEN = {
    "0": "null zero",
    "1": "eins one",
    "2": "zwei two",
    "3": "drei three",
    "4": "vier four",
    "5": "fünf five",
    "6": "sechs six",
    "7": "sieben seven",
    "8": "acht eight",
    "9": "neun nine",
    "+": "addieren add plus addition",
    "-": "subtrahieren subtract minus subtraktion subtraction",
    "×": "multiplizieren multiply mal times multiplikation multiplication",
    "÷": "dividieren divide geteilt division",
    "=": "ist gleich|equals|equal|gleich",
}
_SIGN_OF = {word: sign for sign, words in _SPOKEN.items() for word in (words.split("|") if "|" in words else words.split())}
_SAME_SIGN = {"−": "-", "–": "-", "*": "×", "x": "×", "·": "×", "⋅": "×", "/": "÷", ":": "÷"}
_OPEN = r"(?:open|enter|go\s+(?:in)?to|öffnen?|gehe?\s+(?:in|zu))"
_NOT_JUST_OPEN = r"(?:menu|men[üu]\w*|propert\w*|eigenschaft\w*|and|und|then|dann|with|mit|dialog|new|neu\w*)"


@dataclass(frozen=True)
class Control:
    role: str
    name: str
    box: tuple[int, int, int, int]  # x, y, w, h in the captured picture
    on: bool | None = None  # None if it has no on/off state
    selected: bool = False

    @property
    def is_field(self) -> bool:
        return self.role in _FIELDS

    @property
    def flips(self) -> bool:
        """True if a second click undoes the first. A second click on a radio button changes nothing."""
        return self.on is not None and not self.role.startswith("radio")

    @property
    def is_entry(self) -> bool:
        """True for files and the like, where one click often just selects."""
        return self.role in ("list item", "tree item")

    @property
    def is_one_line(self) -> bool:
        return self.box[3] <= _ONE_LINE

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


def from_nodes(nodes: Iterable) -> list[Control]:
    """The controls among accessibility elements that are visible and whose place is known."""
    found: dict[Control, None] = {}  # some programs tell the same control twice
    for n in nodes:
        editable = "editable" in n.states
        if n.bounds is None or "showing" not in n.states or not (n.role in _CLICKABLE or editable) or n.role == "text" and not editable:
            continue
        on = bool({"checked", "pressed"} & set(n.states)) if n.role in _SWITCHES else None
        found[Control(n.role, " ".join(n.name.split())[:60], tuple(n.bounds), on, "selected" in n.states)] = None
    return list(found)


def _distance(c: Control, x: int, y: int) -> float:
    left, top, w, h = c.box
    dx, dy = max(left - x, 0, x - left - w), max(top - y, 0, y - top - h)
    return (dx * dx + dy * dy) ** 0.5


def at(controls: list[Control], x: int, y: int) -> Control | None:
    """The control at a point, or the only one close to it. The smallest one wins, because a list entry can hold a button."""
    if inside := [c for c in controls if _distance(c, x, y) == 0]:
        return min(inside, key=lambda c: c.box[2] * c.box[3])
    near = sorted((_distance(c, x, y), i) for i, c in enumerate(controls))[:2]
    if not near or near[0][0] > _NEAR or len(near) > 1 and near[1][0] - near[0][0] < _CLEARER:
        return None
    return controls[near[0][1]]


def named(controls: list[Control], name: str) -> Control | None:
    """The control with this name, None if there is none or more than one."""
    wanted = " ".join(name.split()).casefold()
    found = [c for c in controls if wanted and c.name.casefold() == wanted]
    if not found and (key := sign(wanted)):
        found = [c for c in controls if is_key(c.role, c.name, key)]
    return found[0] if len(found) == 1 else None


def sign(text: str) -> str:
    """The digit or sign that a text such as "8", "Acht" or "times" stands for, "" for other texts."""
    text = " ".join(text.split()).casefold()
    text = _SAME_SIGN.get(text, text)
    return text if text in _SPOKEN else _SIGN_OF.get(text, "")


def is_key(role: str, name: str, key: str) -> bool:
    """True for the calculator key with this digit or sign."""
    return "button" in role and sign(name) == key


def asks_to_open(goal: str, name: str) -> bool:
    """True if the goal is plainly to open this file or folder, not to do something else with it."""
    if len(name) < 2:
        return False
    found = re.search(rf"\b{_OPEN}\b([^.,;:]*?)(?<!\w){re.escape(name)}(?!\w)(?:[\"'”“»«]*\s+(\w+))?", goal, re.IGNORECASE)
    return found is not None and not any(re.search(rf"\b{_NOT_JUST_OPEN}\b", part or "", re.IGNORECASE) for part in found.groups())


def field_beside(controls: list[Control], x: int, y: int) -> Control | None:
    """The input field right of a point in the same line: what a click on its label "City" is meant for."""
    line = [c for c in controls if c.box[1] <= y <= c.box[1] + c.box[3] and c.box[0] + c.box[2] > x]
    first = min(line, key=lambda c: c.box[0], default=None)
    return first if first is not None and first.is_field and 0 < first.box[0] - x <= _LABEL_REACH else None


def contains(control: Control, x: int, y: int) -> bool:
    return _distance(control, x, y) == 0


def only_opens(goal: str, name: str) -> bool:
    """True if opening this file or folder is the whole goal."""
    whole = rf"\W*(?:please\s+|bitte\s+)?{_OPEN}\b[^.,;:]*?(?<!\w){re.escape(name)}\W*"
    return asks_to_open(goal, name) and re.fullmatch(whole, goal, re.IGNORECASE) is not None


def new_name(goal: str, name: str) -> str:
    """The name that the goal wants this file to get, "" if it is not about renaming it."""
    if len(name) < 2:
        return ""
    found = re.search(
        rf"\b(?:rename|benenne?|umbenennen)\b[^.,;:]*?(?<!\w){re.escape(name)}(?!\w)[\"'”“»«]*\s+(?:to|into|as|in|zu|nach)\s+[\"'“”„»«]*([^\s\"'“”»«]+)",
        goal,
        re.IGNORECASE,
    )
    return found.group(1).rstrip(".,;:!") if found else ""


def awaited_text(goal: str) -> str:
    """The number or quoted text whose appearance ends the goal, as in "until the result 56 is shown", "" if there is none."""
    tail = re.search(r"\b(?:until|bis)\b(.*)$", goal, re.IGNORECASE | re.DOTALL)
    if tail is None or re.search(r"\b(?:and|then|or|und|dann|oder)\b", re.sub(r'"[^"]*"', "", tail.group(1)), re.IGNORECASE):
        return ""
    text = r'(?:"([^"]+)"|(?<![\w.,])(\d+(?:[.,]\d+)*))'
    shown = r"(?:(?:is|are)\s+)?(?:shown|displayed|visible|appears?|shows\s+up|erscheint|angezeigt|steht|zu\s+sehen)"
    found = re.search(rf"{text}\s+{shown}\b", tail.group(1), re.IGNORECASE) or re.search(
        rf"\b(?:shows|displays|reads|says|zeigt)\s+{text}\W*$", tail.group(1), re.IGNORECASE
    )
    return next((g for g in found.groups() if g), "") if found else ""


def meant(controls: list[Control], hit: Control, goal: str) -> Control:
    """The switch or sign the goal names, if the click hit the one next to it: small models sometimes aim one row too low."""
    if (key := sign(hit.name)) and key in _OPERATORS and "button" in hit.role:
        signs = {
            s
            for word in re.findall(r"(?<=\d)\s*([^\w\s]|x)\s*(?=\d)|([^\W\d]+)", goal)
            for w in word
            if w and (s := sign(w)) and s in _OPERATORS
        }
        wanted = [c for c in controls if len(signs) == 1 and is_key(c.role, c.name, *signs)]
        near = (
            len(wanted) == 1
            and key not in signs
            and max(abs(a - b) for a, b in zip(hit.center, wanted[0].center, strict=True)) <= _BESIDE_KEY
        )
        return wanted[0] if near else hit
    if not hit.flips:
        return hit
    text = goal.casefold()
    named_ones = [c for c in controls if c.flips and len(c.name) >= 3 and c.name.casefold() in text]
    if len(named_ones) != 1 or hit.name.casefold() in text and hit.name:
        return hit
    (x, y), (gx, gy) = hit.center, named_ones[0].center
    return named_ones[0] if abs(x - gx) + abs(y - gy) <= _NEXT_ROW else hit


def same(controls: list[Control], wanted: Control) -> Control | None:
    """The same control in a later reading; it may have moved, but then its name must be unique."""
    alike = [c for c in controls if (c.role, c.name) == (wanted.role, wanted.name)]
    here = [c for c in alike if c.box == wanted.box]
    return here[0] if here else alike[0] if len(alike) == 1 else None


def states(controls: list[Control]) -> str:
    """`On: "Wi-Fi". Off: "Bluetooth".` for the model, "" without switches or with too many to be of help."""
    known = [c for c in controls if c.on is not None and c.name]
    if not known or len(known) > _MAX_LISTED:
        return ""
    parts = []
    for word, value in (("On", True), ("Off", False)):
        if names := [f'"{c.name}"' for c in known if c.on is value]:
            parts.append(f"{word}: {', '.join(names)}.")
    return " ".join(parts)
