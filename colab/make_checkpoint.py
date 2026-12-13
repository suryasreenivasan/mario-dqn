"""Packs the latest training save (models/1-1) into colab/checkpoint.zip, the file the
Colab notebook downloads from the GitHub release tagged "checkpoint".

Publish a newer save with:
    python colab/make_checkpoint.py
    gh release upload checkpoint colab/checkpoint.zip --clobber
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'colab', 'checkpoint.zip')
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ('latest.zip', 'progress.properties', 'best_run.txt', 'best.zip'):
        z.write(os.path.join(ROOT, 'models', '1-1', name), 'models/1-1/' + name)
steps = [l.split('=')[1].strip() for l in open(os.path.join(ROOT, 'models', '1-1', 'progress.properties'))
         if l.startswith('steps=')]
print(f'Wrote {OUT} ({os.path.getsize(OUT) / 1e6:.0f} MB), save from step {steps[0] if steps else "?"}')
