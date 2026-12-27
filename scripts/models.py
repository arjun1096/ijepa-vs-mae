"""Shared code: load the two frozen models and turn photos into features."""
import numpy as np
import torch
from PIL import Image
from transformers import IJepaModel, ViTMAEModel

MODELS = {
    "I-JEPA": (IJepaModel, "facebook/ijepa_vith14_1k", "f157467ea509bc356ff9f61fd3c0d840eec5e04e", {}),
    # mask_ratio=0 turns off MAE's random masking.
    "MAE": (ViTMAEModel, "facebook/vit-mae-huge", "fb81d96af90a5819874d638f8f576033f04e38ef",
            {"mask_ratio": 0.0}),
}
SIZE = 224
N_PATCHES = (SIZE // 14) ** 2  # 256

# The ImageNet values used in both papers' original code. I-JEPA's Hugging Face
# config says 0.5 instead; we deliberately do not use that.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_model(name, dtype=torch.float16):
    cls, repo, revision, config = MODELS[name]
    model, info = cls.from_pretrained(
        repo, revision=revision, dtype=dtype, output_loading_info=True, **config
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"{name}: weights not fully loaded: {info}")
    return model.cuda().eval()


def load_photo(path):
    """Shorter side to 256, then the central 224x224 square, as an RGB image."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    scale = 256 / min(im.size)
    im = im.resize([round(s * scale) for s in im.size], Image.Resampling.BICUBIC)
    left, top = (im.width - SIZE) // 2, (im.height - SIZE) // 2
    return im.crop((left, top, left + SIZE, top + SIZE))


def to_tensor(im):
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


@torch.inference_mode()
def patch_tokens(name, model, batch):
    """Return the 256 patch features per photo, without MAE's extra class token."""
    batch = batch.to("cuda", model.dtype)
    if name == "MAE":
        # Even with no masking, MAE shuffles patches; ordered "noise" keeps them in place.
        noise = torch.arange(N_PATCHES, device="cuda").float().expand(len(batch), -1)
        out = model(batch, noise=noise)
        if out.mask.any():
            raise RuntimeError("MAE is hiding patches")
        tokens = out.last_hidden_state[:, 1:]
    else:
        tokens = model(batch).last_hidden_state
    if tokens.shape[1] != N_PATCHES:
        raise RuntimeError(f"{name}: expected {N_PATCHES} patches, got {tokens.shape[1]}")
    return tokens


def features(name, model, batch):
    """One 1280-number feature per photo: the average of its patch features."""
    return patch_tokens(name, model, batch).float().mean(dim=1)
