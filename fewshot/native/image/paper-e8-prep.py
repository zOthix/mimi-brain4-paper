#!/usr/bin/env python3
"""Paper E8 data prep (findings native/findings/paper_e8.md). Two OMG1 files in the format of omniglot_prep.py (28 x 28, BOX area average of the
105 x 105 drawings, ink 255), read by b4_omni:
  vinyals_test.bin : the 1,692 test classes of the Vinyals split as Snell et al. list them (native/image/splits/vinyals_test.txt: 423 characters x
                     rotations 0, 90, 180, 270 degrees; each rotated character is its own class of 20 drawings; every class's alphabet number is 0).
                     Rotating the 28 x 28 means is exact (a 90 degree turn commutes with area averaging), so it equals rotating first.
  lake_runs.bin    : Lake's 20 one-shot classification runs (github.com/brendenlake/omniglot python/one-shot-classification/all_runs.zip, sha256
                     437c1eea...): 400 classes (run r, class k = r*20 + k-1), 2 drawings each: 0 = the run's training image, 1 = its test image
                     (class_labels.txt maps test item to training class).
usage: paper-e8-prep.py RAW_DIR(images_background, images_evaluation) RUNS_DIR(run01..run20) OUT_DIR"""
import os, sys, struct, hashlib
import numpy as np
from PIL import Image
raw, runs, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__))
def small(path):
    im = Image.open(path).convert("L"); assert im.size == (105, 105), (path, im.size)
    return np.asarray(Image.eval(im, lambda v: 255 - v).resize((28, 28), Image.BOX), dtype=np.uint8)
def write(name, alph, px, per):
    data = b"OMG1" + struct.pack("<4i", 1 + max(alph), len(alph), per, 28) + np.asarray(alph, dtype="<i4").tobytes() + np.concatenate([p.ravel() for p in px]).tobytes()
    p = os.path.join(out, name); open(p, "wb").write(data); print(f"{name}: {len(alph)} classes x {per} drawings, {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}")
# Vinyals test
lines = [l.strip() for l in open(os.path.join(here, "splits", "vinyals_test.txt")) if l.strip()]; assert len(lines) == 1692, len(lines)
px = []; cache = {}
for l in lines:
    a, c, r = l.split("/"); assert r.startswith("rot"); k = int(r[3:]) // 90
    d = None
    for s in ("images_evaluation", "images_background"):
        q = os.path.join(raw, s, a, c)
        if os.path.isdir(q): d = q; break
    assert d, l; key = (d)
    if key not in cache: cache[key] = [small(os.path.join(d, f)) for f in sorted(os.listdir(d))]; assert len(cache[key]) == 20
    for im in cache[key]: pass
    px.append(np.stack([np.rot90(im, k) for im in cache[key]]))
write("vinyals_test.bin", [0] * len(lines), px, 20)
print("test characters in images_evaluation:", sum(1 for d in cache if "images_evaluation" in d), "in images_background:", sum(1 for d in cache if "images_background" in d))
# Lake's runs
px = []; alph = []
for r in range(1, 21):
    rd = os.path.join(runs, "run%02d" % r); pairs = [l.split() for l in open(os.path.join(rd, "class_labels.txt")) if l.strip()]; assert len(pairs) == 20
    tr = {}
    for t, c in pairs: tr[int(os.path.basename(c)[5:7])] = os.path.join(rd, "test", os.path.basename(t)); 
    for k in range(1, 21):
        px.append(np.stack([small(os.path.join(rd, "training", "class%02d.png" % k)), small(tr[k])])); alph.append(r - 1)
write("lake_runs.bin", alph, px, 2)
