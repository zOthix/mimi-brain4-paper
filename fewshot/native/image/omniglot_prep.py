#!/usr/bin/env python3
"""Omniglot (Lake et al.; github.com/brendenlake/omniglot, python/images_background.zip and images_evaluation.zip) to two flat
files the C side reads, one per set, so that a program given only background.bin cannot touch an evaluation character.
usage: omniglot_prep.py RAW_DIR OUT_DIR   (RAW_DIR holds the unzipped images_background/ and images_evaluation/)
File: 'OMG1', int32 nAlphabets, nChars, perChar (20), side (28); int32 alphabet[nChars]; uint8 pixels[nChars][20][28*28]
(ink 255, paper 0; 105x105 resized to 28x28 by area averaging, the size Vinyals et al. 2016 and later work use).
Characters are in sorted order of alphabet name, then character folder, then file name. Nothing is rotated or augmented here."""
import os, sys, struct, hashlib
import numpy as np
from PIL import Image
raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
for name in ("background", "evaluation"):
    root = os.path.join(raw, "images_" + name); alph = sorted(os.listdir(root)); idx = []; px = []
    for a, an in enumerate(alph):
        for cn in sorted(os.listdir(os.path.join(root, an))):
            files = sorted(os.listdir(os.path.join(root, an, cn))); assert len(files) == 20, (an, cn, len(files))
            idx.append(a)
            for f in files:
                im = Image.open(os.path.join(root, an, cn, f)).convert("L"); assert im.size == (105, 105)
                im = Image.eval(im, lambda v: 255 - v).resize((28, 28), Image.BOX); px.append(np.asarray(im, dtype=np.uint8).ravel())
    data = b"OMG1" + struct.pack("<4i", len(alph), len(idx), 20, 28) + np.asarray(idx, dtype="<i4").tobytes() + np.concatenate(px).tobytes()
    path = os.path.join(out, name + ".bin"); open(path, "wb").write(data)
    print(f"{name}: {len(alph)} alphabets, {len(idx)} characters, {len(px)} images, {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}  {path}")
