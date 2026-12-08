"""Render an annotated "how the AI thinks" video of a recorded run.

Replays a run's actions (models/<level>/best_run.txt: first line x, second line one
digit per move) in the emulator. At every move it asks the trained network for its
Q-values (ActionServer, port 6000) and draws, beside the game:
  - the 4 stacked 84x84 grayscale frames the network actually sees,
  - its Q-value for each of the 7 moves (how much future reward it expects),
  - which move was taken and whether it was the network's top choice,
  - the network's best Q-value over time, progress through the level, and the buttons held.

Usage:
  1. Start ActionServer, e.g. with -Dmario.model=models/1-1/latest.zip
  2. venv\\Scripts\\python explain_video.py ..\\models\\1-1\\best_run.txt ..\\videos\\1-1-explained.mp4 1-1 "subtitle"
"""
import shutil
import subprocess
import sys
from collections import deque

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from mario_common import ACTIONS, Runner, encode

RUN_FILE = sys.argv[1] if len(sys.argv) > 1 else '../models/1-1/best_run.txt'
OUT = sys.argv[2] if len(sys.argv) > 2 else '../videos/1-1-explained.mp4'
LEVEL = sys.argv[3] if len(sys.argv) > 3 else '1-1'
SUBTITLE = sys.argv[4] if len(sys.argv) > 4 else ''
SERVER = 'http://localhost:6000/action'

W, H = 1920, 1080
SCALE = 4
GX, GY = 40, 70                  # game area: 1024 x 960
PX, PW = 1104, 1920 - 1104 - 40  # side panel

BG = (16, 18, 25)
CARD = (29, 32, 43)
LINE = (52, 57, 74)
TEXT = (236, 238, 244)
DIM = (146, 153, 170)
GOLD = (255, 196, 61)
GREEN = (88, 214, 132)
ORANGE = (255, 150, 80)
BAR = (82, 112, 210)

LABELS = ['Right', 'Right + Jump', 'Right + Run', 'Right + Run + Jump', 'Jump', 'Left', 'Do nothing']


def font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


F_TITLE = font('segoeuib.ttf', 34)
F_HEAD = font('segoeuib.ttf', 25)
F_BIG = font('segoeuib.ttf', 60)
F_TXT = font('segoeui.ttf', 22)
F_SMALL = font('segoeui.ttf', 18)
F_MONO = font('consola.ttf', 21)


class Collector:
    """Stands in for Runner's recorder to capture every emulator frame of a move."""

    def __init__(self):
        self.frames = []

    def write(self, obs):
        self.frames.append(np.array(obs, dtype=np.uint8))  # copy: the emulator reuses its buffer

    def close(self, *args, **kwargs):
        pass


def shaped(reward, flag):
    """Same reward the trainer used for this run."""
    return max(-1.0, min(1.0, reward / 15.0)) + (1.0 if flag else 0.0)


# ---------------------------------------------------------------- pass 1: Q-values
lines = open(RUN_FILE).read().split()
actions = [int(c) for c in lines[1]]
runner = Runner()
session = requests.Session()

print(f'Pass 1: asking the network about {len(actions)} moves...', flush=True)
frame, _ = runner.reset(LEVEL)
stack = deque([frame] * 4, maxlen=4)
qs, xs = [], []
for a in actions:
    obs = encode(b''.join(f.tobytes() for f in stack))
    qs.append(session.post(SERVER, json={'obs': obs, 'level': LEVEL}, timeout=30).json()['q'])
    frame, _, done, info = runner.step(a)
    stack.append(frame)
    xs.append(info['x_pos'])
    if done:
        break
n = len(qs)
best_q = [max(q) for q in qs]
q_lo, q_hi = min(best_q), max(best_q)
pad = (q_hi - q_lo) * 0.1 + 1e-3
q_lo, q_hi = q_lo - pad, q_hi + pad
x_end = max(xs)
agree = sum(1 for q, a in zip(qs, actions) if int(np.argmax(q)) == a)
print(f'  {n} moves, network agrees with {agree} ({100 * agree / n:.0f}%)', flush=True)


# ---------------------------------------------------------------- drawing
def card(d, x, y, w, h, title=None, note=None):
    d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=CARD)
    if title:
        d.text((x + 20, y + 14), title, font=F_HEAD, fill=TEXT)
    if note:
        d.text((x + 20, y + 46), note, font=F_SMALL, fill=DIM)


def draw_base():
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((GX, 22), f'Deep Q-Network playing Super Mario Bros. {LEVEL}', font=F_TITLE, fill=TEXT)
    if SUBTITLE:
        tw = d.textlength(SUBTITLE, font=F_TXT)
        d.text((W - 40 - tw, 32), SUBTITLE, font=F_TXT, fill=DIM)
    d.rectangle([GX - 2, GY - 2, GX + 256 * SCALE + 1, GY + 240 * SCALE + 1], outline=LINE, width=2)
    return img


BASE = draw_base()


def draw_panel(i, total):
    img = BASE.copy()
    d = ImageDraw.Draw(img)
    q, a = qs[i], actions[i]
    pick = int(np.argmax(q))

    # --- what the AI sees
    y = GY
    card(d, PX, y, PW, 290, 'What the AI sees', '4 latest frames, shrunk to 84x84 grayscale, so it can tell which way things move')
    size, gap = 168, (PW - 4 * 168) // 5
    for k, f in enumerate(stack_at[i]):
        fx = PX + gap + k * (size + gap)
        img.paste(Image.fromarray(f, 'L').resize((size, size), Image.NEAREST).convert('RGB'), (fx, y + 80))
        label = 'now' if k == 3 else f'{3 - k} move{"s" if k < 2 else ""} ago'
        tw = d.textlength(label, font=F_SMALL)
        d.text((fx + (size - tw) / 2, y + 254), label, font=F_SMALL, fill=TEXT if k == 3 else DIM)

    # --- Q-values
    y = GY + 310
    card(d, PX, y, PW, 420, 'How good each move looks', 'Q-value: the future reward the network expects if it presses these buttons now')
    lo, hi = min(q), max(q)
    bx, bw = PX + 250, PW - 250 - 110
    for k in range(7):
        ry = y + 86 + k * 46
        is_pick, is_taken = k == pick, k == a
        d.text((PX + 22, ry + 4), LABELS[k], font=F_TXT, fill=TEXT if is_pick or is_taken else DIM)
        frac = 0.06 + 0.94 * (q[k] - lo) / (hi - lo + 1e-6)
        d.rounded_rectangle([bx, ry + 6, bx + bw, ry + 32], radius=6, fill=(40, 44, 58))
        d.rounded_rectangle([bx, ry + 6, bx + max(12, int(bw * frac)), ry + 32], radius=6,
                            fill=GOLD if is_pick else BAR)
        if is_taken:
            d.rounded_rectangle([PX + 10, ry, PX + PW - 10, ry + 38], radius=8, outline=GREEN, width=3)
        d.text((bx + bw + 14, ry + 6), f'{q[k]:6.2f}', font=F_MONO, fill=TEXT if is_pick else DIM)
    sy = y + 86 + 7 * 46 + 6
    d.rectangle([PX + 22, sy + 6, PX + 40, sy + 24], fill=GOLD)
    d.text((PX + 48, sy + 2), "network's top choice", font=F_SMALL, fill=DIM)
    d.rounded_rectangle([PX + 260, sy + 3, PX + 290, sy + 27], radius=5, outline=GREEN, width=3)
    d.text((PX + 298, sy + 2), 'move Mario made', font=F_SMALL, fill=DIM)

    # --- best Q over time + progress
    y = GY + 750
    card(d, PX, y, PW, 120, None)
    d.text((PX + 20, y + 10), 'Expected future reward over the run', font=F_SMALL, fill=DIM)
    gx0, gx1, gy0, gy1 = PX + 20, PX + PW - 20, y + 40, y + 108
    pts = [(gx0 + (gx1 - gx0) * j / max(1, n - 1),
            gy1 - (gy1 - gy0) * (best_q[j] - q_lo) / (q_hi - q_lo)) for j in range(i + 1)]
    if len(pts) > 1:
        d.line(pts, fill=GOLD, width=3)
    d.ellipse([pts[-1][0] - 5, pts[-1][1] - 5, pts[-1][0] + 5, pts[-1][1] + 5], fill=GOLD)

    # --- move counter, progress, buttons
    y = GY + 890
    card(d, PX, y, PW, 70, None)
    taken_note = ("same as the network's top choice" if a == pick else "differs from the network's top choice")
    d.text((PX + 20, y + 8), f'Move {i + 1}/{n}   x = {xs[i - 1] if i else 40}', font=F_MONO, fill=TEXT)
    d.text((PX + 20, y + 38), taken_note, font=F_SMALL, fill=GREEN if a == pick else ORANGE)
    # buttons held
    held = set(ACTIONS[a])
    bx = PX + PW - 330
    for label, key, w_ in (('<', 'left', 44), ('>', 'right', 44), ('B run', 'B', 92), ('A jump', 'A', 104)):
        on = key in held
        d.rounded_rectangle([bx, y + 15, bx + w_, y + 55], radius=10,
                            fill=GREEN if on else (44, 48, 62), outline=None)
        tw = d.textlength(label, font=F_TXT)
        d.text((bx + (w_ - tw) / 2, y + 20), label, font=F_TXT, fill=(10, 20, 14) if on else DIM)
        bx += w_ + 12
    # level progress bar under the game
    px0, px1, py = GX + 150, GX + 1024, GY + 240 * SCALE + 14
    d.text((GX, py - 7), 'level progress', font=F_SMALL, fill=DIM)
    d.rounded_rectangle([px0, py, px1, py + 14], radius=7, fill=(40, 44, 58))
    cur = xs[i - 1] if i else 40
    d.rounded_rectangle([px0, py, px0 + max(14, int((px1 - px0) * cur / x_end)), py + 14], radius=7, fill=GREEN)
    return np.array(img)


def put_game(canvas, rgb):
    canvas[GY:GY + 240 * SCALE, GX:GX + 256 * SCALE] = rgb.repeat(SCALE, 0).repeat(SCALE, 1)


def title_card():
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    rows = [
        (F_BIG, TEXT, f'Teaching an AI to play Mario {LEVEL}'),
        (F_HEAD, DIM, SUBTITLE or 'Deep Q-Network trained from raw pixels'),
        (None, None, ''),
        (F_TXT, TEXT, 'The AI only sees the screen and only gets a reward for moving right and reaching the flag.'),
        (F_TXT, TEXT, 'Nobody told it what a pipe, a Goomba, or a pit is.'),
        (None, None, ''),
        (F_TXT, GOLD, 'Right panel: what the network sees, and how good it thinks each button combo is.'),
        (F_SMALL, DIM, "Moves are from that training run (some were random exploration); the bars are the trained network's view of each moment."),
    ]
    y = 330
    for f, c, t in rows:
        if f is None:
            y += 30
            continue
        tw = d.textlength(t, font=f)
        d.text(((W - tw) / 2, y), t, font=f, fill=c)
        y += f.size + 22
    return np.array(img)


# ---------------------------------------------------------------- pass 2: render
ffmpeg = shutil.which('ffmpeg')
proc = subprocess.Popen(
    [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
     '-r', '60', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
     '-movflags', '+faststart', OUT],
    stdin=subprocess.PIPE,
    creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))

intro = title_card().tobytes()
for _ in range(60 * 5):
    proc.stdin.write(intro)

print('Pass 2: rendering...', flush=True)
frame, _ = runner.reset(LEVEL)
first_rgb = np.array(runner.env.unwrapped.screen, dtype=np.uint8)
stack = deque([frame] * 4, maxlen=4)
stack_at = [None] * n
total = 0.0
canvas = None
for i in range(n):
    stack_at[i] = list(stack)
    canvas = draw_panel(i, total)
    col = Collector()
    runner.recorder = col
    frame, r, done, info = runner.step(actions[i])
    runner.recorder = None
    stack.append(frame)
    total += shaped(r, info['flag_get'])
    if i == 0:
        put_game(canvas, first_rgb)
        proc.stdin.write(canvas.tobytes())
    for rgb in col.frames:
        put_game(canvas, rgb)
        proc.stdin.write(canvas.tobytes())
    if i % 100 == 0:
        print(f'  move {i}/{n}', flush=True)
    if done:
        break

# outro: hold the last frame with a banner
img = Image.fromarray(canvas)
d = ImageDraw.Draw(img)
msg = 'LEVEL CLEAR' if info.get('flag_get') else 'END OF RUN'
tw = d.textlength(msg, font=F_BIG)
cx, cy = GX + 512, GY + 300
d.rounded_rectangle([cx - tw / 2 - 40, cy - 20, cx + tw / 2 + 40, cy + 90], radius=18, fill=(0, 0, 0))
d.text((cx - tw / 2, cy), msg, font=F_BIG, fill=GOLD)
outro = np.array(img).tobytes()
for _ in range(60 * 3):
    proc.stdin.write(outro)
proc.stdin.close()
proc.wait()
print('Saved', OUT, flush=True)
