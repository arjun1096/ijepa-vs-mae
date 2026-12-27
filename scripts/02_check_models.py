"""Step 3: check both models run on the GPU, their memory use, and MAE's masking."""
import gc
from pathlib import Path

import torch
import torch.nn.functional as F

from models import MODELS, features, load_model, load_photo, patch_tokens, to_tensor

ROOT = Path(__file__).resolve().parent.parent
GB = 1024**3
BATCH = 32


def free():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def check_mae_masking(model, batch):
    x = batch[:4].to("cuda", model.dtype)
    with torch.inference_mode():
        out = model(x)  # the model's own random shuffle, masking set to 0
        kept = out.last_hidden_state.shape[1] - 1
        print(f"  masking off: {kept} patches used, {int(out.mask[0].sum())} hidden")
        shuffled = out.last_hidden_state[:, 1:].float().mean(1)
        ordered = features("MAE", model, batch[:4])
        cos = F.cosine_similarity(shuffled, ordered).min().item()
        print(f"  shuffled vs in-order patches, average feature similarity: {cos:.5f}")

        model.config.mask_ratio = 0.75  # contrast: the default setting
        out = model(x)
        model.config.mask_ratio = 0.0
        print(f"  default setting for contrast: {out.last_hidden_state.shape[1] - 1} "
              f"patches used, {int(out.mask[0].sum())} hidden")


def main():
    lines = (ROOT / "data/annotations/trainval.txt").read_text().splitlines()
    names = [line.split()[0] for line in lines[:: len(lines) // BATCH][:BATCH]]
    batch = torch.stack([to_tensor(load_photo(ROOT / f"data/images/{n}.jpg")) for n in names])
    total = torch.cuda.get_device_properties(0).total_memory / GB
    print(f"{torch.cuda.get_device_name(0)}, {total:.1f} GB; {len(batch)} practice photos")

    for name in MODELS:
        print(name)
        free()
        model = load_model(name)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        loaded = torch.cuda.memory_allocated() / GB
        tokens = patch_tokens(name, model, batch)
        print(f"  device {tokens.device}, {params:.0f}M parameters, patch features {tuple(tokens.shape)}")
        print(f"  GPU memory: {loaded:.2f} GB loaded, "
              f"{torch.cuda.max_memory_allocated() / GB:.2f} GB peak with {BATCH} photos, "
              f"{torch.cuda.max_memory_reserved() / GB:.2f} GB reserved")
        half = features(name, model, batch)
        print(f"  feature shape {tuple(half.shape)}, all finite: {bool(half.isfinite().all())}")
        if name == "MAE":
            check_mae_masking(model, batch)

        del model, tokens
        free()
        model = load_model(name, torch.float32)
        full = torch.cat([features(name, model, b) for b in batch.split(8)])
        cos = F.cosine_similarity(half, full).min().item()
        print(f"  half vs full precision, lowest similarity: {cos:.5f}")
        del model
    free()


if __name__ == "__main__":
    main()
