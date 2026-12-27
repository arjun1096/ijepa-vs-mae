"""Step 2: download Oxford-IIIT Pets, check the official split, save an example grid.

Run from anywhere:  .venv\\Scripts\\python.exe scripts\\01_get_data.py
"""
import hashlib
import random
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
URL = "https://thor.robots.ox.ac.uk/pets/"
# MD5 values published in torchvision's Oxford-IIIT Pets loader.
ARCHIVES = {
    "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
}


def md5(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def download_and_extract():
    DATA.mkdir(exist_ok=True)
    for name, expected in ARCHIVES.items():
        archive = DATA / name
        if not archive.exists():
            print(f"Downloading {name} ...", flush=True)
            part = archive.with_suffix(".part")
            urllib.request.urlretrieve(URL + name, part)
            part.replace(archive)
        if md5(archive) != expected:
            raise SystemExit(f"{archive} does not match its published checksum")
        print(f"{name}: checksum OK", flush=True)
        done = DATA / f".{name}.extracted"
        if not done.exists():
            with tarfile.open(archive) as tar:
                tar.extractall(DATA, filter="data")
            done.touch()


def read_split(name):
    """Return a list of (photo name, breed id 1-37, species 1=cat 2=dog)."""
    rows = []
    for line in (DATA / "annotations" / f"{name}.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            photo, breed, species, _ = line.split()
            rows.append((photo, int(breed), int(species)))
    return rows


def breed_name(photo):
    return photo.rsplit("_", 1)[0].replace("_", " ").title()


def check(splits):
    hashes = defaultdict(set)
    modes = Counter()
    for split, rows in splits.items():
        per_breed = Counter(breed for _, breed, _ in rows)
        species = {breed: s for _, breed, s in rows}
        print(
            f"{split}: {len(rows)} photos, {len(per_breed)} breeds "
            f"({sum(s == 1 for s in species.values())} cat, "
            f"{sum(s == 2 for s in species.values())} dog), "
            f"{min(per_breed.values())}-{max(per_breed.values())} photos per breed"
        )
        for photo, _, _ in rows:
            path = DATA / "images" / f"{photo}.jpg"
            with Image.open(path) as im:
                modes[im.mode] += 1
                im.convert("RGB")  # forces a full decode, so broken files fail here
            hashes[md5(path)].add((split, photo))
    names = [set(r[0] for r in rows) for rows in splits.values()]
    print("photo names in both splits:", len(names[0] & names[1]))
    dupes = [v for v in hashes.values() if len(v) > 1]
    across = [v for v in dupes if len({s for s, _ in v}) > 1]
    print(f"identical files: {len(dupes)} groups, {len(across)} spanning both splits")
    for group in across:
        print("   ", sorted(group))
    print("image modes:", dict(modes))


def save_grid(rows, path, cols=4, n_rows=3, size=224, label=30, gap=10):
    """One photo from each of 12 random breeds, taken from the practice split."""
    rng = random.Random(0)
    by_breed = defaultdict(list)
    for photo, breed, _ in rows:
        by_breed[breed].append(photo)
    picks = [rng.choice(by_breed[b]) for b in rng.sample(sorted(by_breed), cols * n_rows)]
    grid = Image.new(
        "RGB",
        (cols * (size + gap) + gap, n_rows * (size + label + gap) + gap),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=16)
    for i, photo in enumerate(picks):
        x = gap + (i % cols) * (size + gap)
        y = gap + (i // cols) * (size + label + gap)
        with Image.open(DATA / "images" / f"{photo}.jpg") as im:
            grid.paste(ImageOps.fit(im.convert("RGB"), (size, size)), (x, y))
        draw.text((x + size / 2, y + size + label / 2), breed_name(photo),
                  fill="black", font=font, anchor="mm")
    path.parent.mkdir(exist_ok=True)
    grid.save(path)
    print("saved", path)


if __name__ == "__main__":
    download_and_extract()
    splits = {"trainval": read_split("trainval"), "test": read_split("test")}
    check(splits)
    save_grid(splits["trainval"], RESULTS / "example_photos.png")
