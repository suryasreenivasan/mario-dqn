"""Collect every EVAL line from logs/train*.log into docs/progress.csv and plot docs/progress.png.

    venv\Scripts\python plot_progress.py
"""
import csv
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DOCS = os.path.join(ROOT, 'docs')
FLAG_X = 3161  # Mario's x when he grabs the 1-1 flagpole
# Changes made during training (step, label), drawn as markers on the chart.
CHANGES = [(600_000, 'checkpoint starts'), (700_000, 'anti-wall penalty'), (1_550_000, 'lower learning rate'),
           (2_750_000, 'Colab GPU run'), (4_150_000, 'laptop + Colab split')]
# Evaluations after the split come from the laptop run; the Colab run's are in docs/TRAINING_LOG.md.

pat = re.compile(r'\[(\S+)\] EVAL step (\d+) \| greedy: (\w+) x=(\d+) \| noisy clears (\d)/4 avgX=(\d+)')
rows = {}
for path in glob.glob(os.path.join(ROOT, 'logs', '**', 'train*.log'), recursive=True):
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = pat.search(line)
            if m:
                level, step, result, x, clears, avg = m.groups()
                rows[(level, int(step))] = (result, int(x), int(clears), int(avg))

os.makedirs(DOCS, exist_ok=True)
with open(os.path.join(DOCS, 'progress.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['level', 'step', 'greedy_result', 'greedy_x', 'noisy_clears', 'noisy_avg_x'])
    for (level, step), v in sorted(rows.items()):
        w.writerow([level, step, *v])

pts = sorted((s, v) for (lvl, s), v in rows.items() if lvl == '1-1')
steps = [s / 1e6 for s, _ in pts]
greedy = [v[1] if v[0] == 'failed' else FLAG_X for _, v in pts]
noisy = [v[3] for _, v in pts]

BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.family': 'Segoe UI', 'font.size': 11})
fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
ax.plot(steps, greedy, color=BLUE, lw=2, marker='o', ms=5, label='No-randomness test run (greedy)')
ax.plot(steps, noisy, color=ORANGE, lw=2, marker='s', ms=5, label='Average of 4 slightly random runs')
ax.axhline(FLAG_X, color=MUTED, lw=1, ls='--')
ax.text(steps[0], FLAG_X + 40, 'flagpole (level clear)', color=MUTED, fontsize=10, va='bottom')
shown = [(s, label) for s, label in CHANGES if steps and s / 1e6 <= steps[-1]]
for k, (s, label) in enumerate(shown):
    ax.axvline(s / 1e6, color='#cfcfcf', lw=1.2, ls=':', zorder=0)
    ax.text(s / 1e6, FLAG_X - 140 - (k % 2) * 190, ' ' + label, color=MUTED, fontsize=9.5, va='top')
best = max(range(len(greedy)), key=lambda i: greedy[i]) if greedy else None
if best is not None:
    ax.annotate(f'best: x={greedy[best]}', (steps[best], greedy[best]), xytext=(8, 8),
                textcoords='offset points', color=INK, fontsize=10)
ax.set_xlabel('Training steps (millions; 1 step = 4 game frames)', color=INK)
ax.set_ylabel('How far Mario got (x position)', color=INK)
ax.set_title('Level 1-1: how far the AI gets in its evaluation runs', color=INK, loc='left', fontsize=14, weight='bold', pad=30)
ax.set_ylim(0, FLAG_X + 300)
ax.grid(axis='y', color=GRID, lw=1)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_color('#bdbdbd')
ax.tick_params(colors=MUTED)
ax.legend(loc='lower right', bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(DOCS, 'progress.png'), facecolor='white')
print(f'{len(pts)} evaluations -> docs/progress.csv, docs/progress.png')
