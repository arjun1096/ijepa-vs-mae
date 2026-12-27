"""Step 4: turn every photo into features and save them.

  03_extract_features.py --preview   save the covered-photo grid and estimate the run time
  03_extract_features.py             full run; run it again to resume after an interruption
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers.utils import logging

from covering import BLOCKS, GREY, SEED, block_positions, cover
from models import MODELS, features, load_model, load_photo, to_tensor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "features"
PARTS = OUT / "parts"
BATCH = 32
CHUNK = 256  # photos per saved progress file
CONDITIONS = {"trainval": [0], "test": [0, 25, 50]}
SETTINGS = {
    "seed": SEED, "grey": GREY, "chunk": CHUNK, "blocks": {str(k): v for k, v in BLOCKS.items()},
    "revisions": {name: spec[2] for name, spec in MODELS.items()},
}


def read_split(split):
    lines = (ROOT / f"data/annotations/{split}.txt").read_text().splitlines()
    rows = [line.split() for line in lines if line and not line.startswith("#")]
    return [r[0] for r in rows], np.array([int(r[1]) for r in rows])


def load_array(name):
    return np.array(load_photo(ROOT / f"data/images/{name}.jpg"))


def extract(model_name, model, pool, names, positions, percents):
    """Features for some photos: one (photos, 1280) array per covering level."""
    photos = list(pool.map(load_array, names))
    result = {}
    for percent in percents:
        rows = []
        for i in range(0, len(photos), BATCH):
            batch = [cover(p, percent, pos)
                     for p, pos in zip(photos[i : i + BATCH], positions[i : i + BATCH])]
            batch = torch.stack([to_tensor(b) for b in batch])
            rows.append(features(model_name, model, batch).cpu().numpy())
        result[f"covered_{percent}"] = np.concatenate(rows)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError(f"{model_name}: features contain invalid numbers")
    return result


def save_npz(path, **arrays):
    """Write to a temporary file first, so an interruption never leaves half a file."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)


def save_preview(path, n_rows=4, size=224, gap=10, header=30):
    names, _ = read_split("test")
    positions = block_positions(len(names))
    picks = np.linspace(0, len(names) - 1, n_rows + 2).astype(int)[1:-1]
    grid = Image.new("RGB", (3 * (size + gap) + gap, header + n_rows * (size + gap) + gap), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=16)
    for col, (percent, title) in enumerate({0: "Uncovered", 25: "25% covered", 50: "50% covered"}.items()):
        x = gap + col * (size + gap)
        draw.text((x + size / 2, header / 2 + 4), title, fill="black", font=font, anchor="mm")
        for row, i in enumerate(picks):
            photo = cover(load_array(names[i]), percent, positions[i])
            grid.paste(Image.fromarray(photo), (x, header + gap // 2 + row * (size + gap)))
    path.parent.mkdir(exist_ok=True)
    grid.save(path)
    print("saved", path)


def estimate(pool, n=128):
    """Time n exam photos at all three covering levels, then scale up."""
    names, _ = read_split("test")
    positions = block_positions(len(names))
    n_train = len(read_split("trainval")[0])
    total = 0
    for model_name in MODELS:
        start = time.perf_counter()
        model = load_model(model_name)
        load = time.perf_counter() - start
        extract(model_name, model, pool, names[:BATCH], positions, [0])  # warm-up
        seconds = {}
        for percents in ([0], [0, 25, 50]):
            start = time.perf_counter()
            extract(model_name, model, pool, names[BATCH : BATCH + n], positions[BATCH:], percents)
            seconds[len(percents)] = (time.perf_counter() - start) / n
        run = load + n_train * seconds[1] + len(names) * seconds[3]
        print(f"{model_name}: about {run / 60:.1f} minutes (loading {load:.0f} s)")
        total += run
        del model
        torch.cuda.empty_cache()
    print(f"Full run: about {total / 60:.0f} minutes")


def full_run(pool):
    PARTS.mkdir(parents=True, exist_ok=True)
    settings = OUT / "settings.json"
    text = json.dumps(SETTINGS, indent=2)
    if settings.exists() and settings.read_text() != text:
        raise SystemExit("Settings changed since the saved features were made; delete features/ first")
    settings.write_text(text)

    start = time.perf_counter()
    for model_name in MODELS:
        model = None
        for split, percents in CONDITIONS.items():
            final = OUT / f"{model_name}_{split}.npz"
            if final.exists():
                print(f"{model_name} {split}: already finished", flush=True)
                continue
            names, labels = read_split(split)
            positions = block_positions(len(names))
            parts = []
            for i in range(0, len(names), CHUNK):
                part = PARTS / f"{model_name}_{split}_{i:05d}.npz"
                parts.append(part)
                if part.exists():
                    print(f"{model_name} {split}: {part.name} already saved, skipping", flush=True)
                    continue
                if model is None:
                    model = load_model(model_name)
                chunk = slice(i, i + CHUNK)
                save_npz(part, **extract(model_name, model, pool, names[chunk], positions[chunk], percents))
                print(f"{model_name} {split}: {min(i + CHUNK, len(names))}/{len(names)} photos, "
                      f"{(time.perf_counter() - start) / 60:.1f} min", flush=True)
            loaded = [np.load(p) for p in parts]
            merged = {k: np.concatenate([d[k] for d in loaded]) for k in loaded[0].files}
            if any(v.shape != (len(names), 1280) for v in merged.values()):
                raise RuntimeError(f"{model_name} {split}: wrong feature shape")
            save_npz(final, names=np.array(names), labels=labels, positions=positions, **merged)
        del model
        torch.cuda.empty_cache()
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    logging.set_verbosity_error()
    with ThreadPoolExecutor(8) as pool:
        if args.preview:
            save_preview(ROOT / "results/covered_examples.png")
            estimate(pool)
        else:
            full_run(pool)
