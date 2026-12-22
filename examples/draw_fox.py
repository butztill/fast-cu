#!/usr/bin/env python3
"""Draw an anthropomorphic fox in KolourPaint using fast-cu's persistent UInputController."""

import math
import sys
import time

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast_cu.input_ctrl import UInputController

# Canvas centre in desktop pixels, set from the command line (see main)
CX = CY = 0
S = 1.0  # scale factor


def bezier(p0, p1, p2, p3, n=18):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((CX + int(round(x * S)), CY + int(round(y * S))))
    return pts


def quad(p0, p1, p2, n=14):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((CX + int(round(x * S)), CY + int(round(y * S))))
    return pts


def ellipse(cx, cy, rx, ry, n=20, a0=0.0, a1=2 * math.pi):
    pts = []
    for i in range(n + 1):
        a = a0 + (a1 - a0) * (i / n)
        x = cx + rx * math.cos(a)
        y = cy + ry * math.sin(a)
        pts.append((CX + int(round(x * S)), CY + int(round(y * S))))
    return pts


def line(p0, p1, n=8):
    return [
        (
            CX + int(round((p0[0] + (p1[0] - p0[0]) * (i / n)) * S)),
            CY + int(round((p0[1] + (p1[1] - p0[1]) * (i / n)) * S)),
        )
        for i in range(n + 1)
    ]


def build_anthro_fox_strokes():
    strokes = []

    # --- 1. HEAD OUTLINE (forehead + ears + fluffy cheeks) ---
    # Forehead curve between ears
    strokes.append(quad((-48, -165), (0, -182), (48, -165)))

    # Left ear (big expressive fox ear)
    strokes.append(bezier((-48, -165), (-92, -255), (-125, -285), (-128, -288)))
    strokes.append(bezier((-128, -288), (-142, -230), (-132, -165), (-102, -120)))
    # Left ear inner triangle + tufts
    strokes.append(bezier((-62, -162), (-95, -230), (-115, -256), (-116, -260)))
    strokes.append(bezier((-116, -260), (-122, -210), (-112, -165), (-94, -135)))
    strokes.append(line((-92, -195), (-76, -182), 5))
    strokes.append(line((-98, -172), (-78, -166), 5))

    # Right ear (big expressive fox ear)
    strokes.append(bezier((48, -165), (92, -255), (125, -285), (128, -288)))
    strokes.append(bezier((128, -288), (142, -230), (132, -165), (102, -120)))
    # Right ear inner triangle + tufts
    strokes.append(bezier((62, -162), (95, -230), (115, -256), (116, -260)))
    strokes.append(bezier((116, -260), (122, -210), (112, -165), (94, -135)))
    strokes.append(line((92, -195), (76, -182), 5))
    strokes.append(line((98, -172), (78, -166), 5))

    # Left fluffy cheek ruff (3 crisp spikes)
    strokes.append(bezier((-102, -120), (-118, -95), (-128, -75), (-145, -58)))
    strokes.append(line((-145, -58), (-118, -50), 5))
    strokes.append(line((-118, -50), (-136, -30), 5))
    strokes.append(line((-136, -30), (-102, -26), 5))
    strokes.append(quad((-102, -26), (-74, -4), (-44, 6)))

    # Right fluffy cheek ruff (3 crisp spikes)
    strokes.append(bezier((102, -120), (118, -95), (128, -75), (145, -58)))
    strokes.append(line((145, -58), (118, -50), 5))
    strokes.append(line((118, -50), (136, -30), 5))
    strokes.append(line((136, -30), (102, -26), 5))
    strokes.append(quad((102, -26), (74, -4), (44, 6)))

    # --- 2. MUZZLE, NOSE & SMILE ---
    # Muzzle bridge / cheek fur separation line
    strokes.append(bezier((-98, -62), (-58, -52), (-30, -32), (-16, -18)))
    strokes.append(bezier((98, -62), (58, -52), (30, -32), (16, -18)))
    # Lower muzzle chin
    strokes.append(quad((-44, 6), (0, 22), (44, 6)))
    # Nose (triangular-rounded fox nose)
    strokes.append(quad((-16, -34), (0, -40), (16, -34)))
    strokes.append(quad((-16, -34), (-6, -16), (0, -16)))
    strokes.append(quad((16, -34), (6, -16), (0, -16)))
    # Smile
    strokes.append(line((0, -16), (0, -6), 4))
    strokes.append(quad((0, -6), (-18, 6), (-32, -8)))
    strokes.append(quad((0, -6), (18, 6), (32, -8)))

    # --- 3. EXPRESSIVE EYES & EYEBROWS ---
    # Left eye
    strokes.append(ellipse(-48, -92, 18, 22, 18))
    strokes.append(ellipse(-44, -90, 9, 13, 14))
    # Left eyebrow
    strokes.append(quad((-72, -124), (-48, -138), (-22, -120)))
    # Right eye
    strokes.append(ellipse(48, -92, 18, 22, 18))
    strokes.append(ellipse(44, -90, 9, 13, 14))
    # Right eyebrow
    strokes.append(quad((72, -124), (48, -138), (22, -120)))

    # Hair tuft on forehead (gives strong anthro character vibe!)
    strokes.append(quad((-20, -172), (-8, -212), (12, -192)))
    strokes.append(quad((12, -192), (24, -206), (26, -170)))

    # --- 4. NECK, SCARF & CHEST FLUFF ---
    # Neck sides
    strokes.append(line((-36, 12), (-40, 44), 5))
    strokes.append(line((36, 12), (40, 44), 5))
    # Cozy scarf / collar
    strokes.append(bezier((-58, 42), (-20, 62), (20, 62), (58, 42)))
    strokes.append(bezier((-64, 68), (-20, 90), (20, 90), (64, 68)))
    strokes.append(line((-58, 42), (-64, 68), 5))
    strokes.append(line((58, 42), (64, 68), 5))
    # Fluffy chest tuft peeking out
    strokes.append(line((-24, 84), (-32, 118), 5))
    strokes.append(line((-32, 118), (-10, 108), 5))
    strokes.append(line((-10, 108), (0, 136), 5))
    strokes.append(line((0, 136), (10, 108), 5))
    strokes.append(line((10, 108), (32, 118), 5))
    strokes.append(line((32, 118), (24, 84), 5))

    # --- 5. ANTHRO TORSO, SHOULDERS & JACKET ---
    # Left shoulder & arm down
    strokes.append(bezier((-64, 68), (-118, 80), (-148, 125), (-154, 195)))
    strokes.append(line((-154, 195), (-160, 275), 8))
    strokes.append(line((-102, 148), (-104, 275), 8))
    # Left jacket lapel
    strokes.append(line((-64, 68), (-36, 195), 8))
    # Left waist / torso edge
    strokes.append(bezier((-102, 200), (-96, 240), (-90, 265), (-92, 295)))

    # Right shoulder & WAVING arm!
    strokes.append(bezier((64, 68), (118, 78), (156, 106), (195, 135)))
    strokes.append(bezier((195, 135), (222, 100), (235, 65), (232, 30)))
    strokes.append(bezier((102, 140), (146, 164), (178, 168), (198, 152)))
    strokes.append(bezier((198, 152), (218, 118), (222, 82), (212, 46)))
    # Cute waving paw with finger beans / pads outline
    strokes.append(ellipse(226, 20, 24, 26, 16))
    # Finger tips
    strokes.append(quad((204, 8), (200, -14), (214, -10)))
    strokes.append(quad((214, -10), (218, -26), (230, -10)))
    strokes.append(quad((230, -10), (238, -22), (244, -2)))
    strokes.append(quad((244, -2), (254, -4), (248, 18)))

    # Right jacket lapel & torso edge
    strokes.append(line((64, 68), (36, 195), 8))
    strokes.append(bezier((102, 140), (96, 220), (92, 260), (94, 295)))
    # Jacket bottom & shirt hem
    strokes.append(line((-158, 295), (102, 295), 10))
    # Hoodie zipper line
    strokes.append(line((-4, 136), (-4, 295), 8))

    # --- 6. BIG BUSHY FOX TAIL (curving up on the left!) ---
    strokes.append(bezier((-94, 265), (-220, 290), (-300, 190), (-292, 55)))
    strokes.append(bezier((-292, 55), (-286, -15), (-252, -52), (-232, -62)))
    strokes.append(bezier((-232, -62), (-212, 20), (-188, 120), (-148, 165)))
    # Tail tip zigzag (white tip boundary!)
    strokes.append(line((-262, -18), (-248, 0), 4))
    strokes.append(line((-248, 0), (-234, -10), 4))
    strokes.append(line((-234, -10), (-220, 10), 4))
    strokes.append(line((-220, 10), (-206, -4), 4))

    return strokes


def main():
    global CX, CY
    if len(sys.argv) != 5:
        sys.exit("usage: draw_fox.py DESKTOP_W DESKTOP_H CANVAS_CENTER_X CANVAS_CENTER_Y")
    desktop_w, desktop_h, CX, CY = map(int, sys.argv[1:])
    ui = UInputController(desktop_w, desktop_h)
    strokes = build_anthro_fox_strokes()
    t0 = time.monotonic()
    total_pts = 0
    for s in strokes:
        res = ui.stroke(s, button="left", step_delay_ms=1.5)
        total_pts += res.get("points", 0)
        time.sleep(0.015)
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    ui.close()
    print(f"Drew {len(strokes)} strokes ({total_pts} points) in {elapsed_ms} ms")


if __name__ == "__main__":
    main()
