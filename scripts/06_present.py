"""Step 6: make the results page, the chart and the example photos from saved results."""
import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from covering import cover
from models import load_photo

step5 = importlib.import_module("04_train_and_score")
RESULTS = step5.RESULTS
CHANCE = 100 / 37
SHOTS, PICK, EXAMPLE_SEED, N_EXAMPLES = 10, 0, 0, 4  # for the example photos
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"I-JEPA": "#257de0", "MAE": "#f47230"}
CREDIT = "Oxford-IIIT Pet Dataset, Parkhi et al. (2012), CC BY-SA 4.0"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def summarise(runs, keys):
    """Averages from the individual runs, so numbers are rounded only once, when shown."""
    summary = runs.groupby(keys + ["model"])["accuracy"].agg(["mean", "std"]).unstack()
    summary.columns = [f"{m} {stat}" for stat, m in summary.columns]
    summary["gap mean"] = summary["I-JEPA mean"] - summary["MAE mean"]
    return summary.reset_index()


def make_chart(summary, path):
    data = summary[summary["photos_per_breed"] == 10]
    # 1080x1350 pixels: LinkedIn's portrait shape, which fills most of a phone screen.
    fig = plt.figure(figsize=(5.4, 6.75), dpi=200, facecolor="white")
    ax = fig.add_axes([0.115, 0.205, 0.70, 0.575])
    x = data["covered"].to_numpy()
    for model, color in COLORS.items():
        y, spread = data[f"{model} mean"].to_numpy(), data[f"{model} std"].to_numpy()
        ax.errorbar(x, y, yerr=spread, color=color, linewidth=2.5, elinewidth=1.5, capsize=4,
                    marker="o", markersize=9, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        above = model == "I-JEPA"
        for xi, yi, s in zip(x, y, spread):
            ax.annotate(f"{yi:.0f}%", (xi, yi + s if above else yi - s),
                        xytext=(0, 7 if above else -7), textcoords="offset points",
                        ha="center", va="bottom" if above else "top",
                        fontsize=15, fontweight="bold", color=INK)
        ax.annotate(model, (x[-1], y[-1]), xytext=(17, 0), textcoords="offset points",
                    va="center", fontsize=16, fontweight="bold", color=INK, annotation_clip=False)
    ax.axhline(CHANCE, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=2)
    ax.annotate(f"Random guessing: {CHANCE:.1f}%", (0, CHANCE), xytext=(0, 5),
                textcoords="offset points", fontsize=12.5, color=MUTED)
    ax.set(xlim=(-5, 55), ylim=(0, 100), xticks=x, yticks=range(0, 101, 20))
    ax.set_xticklabels([f"{v}%" for v in x])
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax.tick_params(length=0, labelsize=13, labelcolor=MUTED, pad=6)
    ax.set_xlabel("How much of the photo was covered", fontsize=14, color=MUTED, labelpad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.text(0.04, 0.965, "I-JEPA coped better than MAE\nwhen pet photos were covered",
             fontsize=19, fontweight="bold", color=INK, va="top", linespacing=1.15)
    fig.text(0.04, 0.855, "% of breeds named correctly, 10 example photos per breed",
             fontsize=12.5, color=MUTED, va="top")
    fig.text(0.04, 0.022,
             "Frozen models + logistic regression. 3,669 test photos, 37 breeds.\n"
             "Average of 5 random picks; thin bars show ±1 standard deviation.\n"
             "Data: Oxford-IIIT Pet Dataset, Parkhi et al., CC BY-SA 4.0",
             fontsize=10.5, color=MUTED, va="bottom", linespacing=1.35)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def predictions(runs):
    """Refit one step 5 classifier per model with its saved C; check it gives the same scores."""
    predicted = {}
    for m in step5.MODELS:
        train = np.load(step5.ROOT / f"features/{m}_trainval.npz")
        test = np.load(step5.ROOT / f"features/{m}_test.npz")
        chosen = step5.pick_photos(train["labels"], SHOTS, PICK)
        saved = runs[(runs["model"] == m) & (runs["photos_per_breed"] == SHOTS) & (runs["pick"] == PICK)]
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=saved["C"].iloc[0], max_iter=5000))
        classifier.fit(train["covered_0"][chosen], train["labels"][chosen])
        for covered in step5.COVERED:
            predicted[m, covered] = classifier.predict(test[f"covered_{covered}"])
            accuracy = 100 * (predicted[m, covered] == test["labels"]).mean()
            expected = saved.loc[saved["covered"] == covered, "accuracy"].iloc[0]
            if abs(accuracy - expected) > 0.05:
                raise RuntimeError(f"{m} at {covered}%: {accuracy:.2f} now, {expected:.2f} in step 5")
    return predicted, test["names"], test["labels"], test["positions"]


def make_examples(predicted, names, labels, positions, covered, path):
    breeds = {b: n.rsplit("_", 1)[0].replace("_", " ").title() for n, b in zip(names, labels)}
    ijepa, mae = predicted["I-JEPA", covered], predicted["MAE", covered]
    groups = {
        "I-JEPA right, MAE wrong": (ijepa == labels) & (mae != labels),
        "MAE right, I-JEPA wrong": (mae == labels) & (ijepa != labels),
    }
    rng = np.random.default_rng(EXAMPLE_SEED)
    fig, axes = plt.subplots(2, N_EXAMPLES, figsize=(12, 8.6), dpi=130, facecolor="white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.845, bottom=0.135, wspace=0.06, hspace=0.62)
    for row, (title, mask) in enumerate(groups.items()):
        picks = rng.choice(np.flatnonzero(mask), N_EXAMPLES, replace=False)
        for ax, i in zip(axes[row], picks):
            photo = np.array(load_photo(step5.ROOT / f"data/images/{names[i]}.jpg"))
            ax.imshow(Image.fromarray(cover(photo, covered, positions[i])))
            ax.axis("off")
            text = [f"True breed: {breeds[labels[i]]}"]
            text += [f"{'✓' if p[i] == labels[i] else '✗'} {m}: {breeds[p[i]]}"
                     for m, p in (("I-JEPA", ijepa), ("MAE", mae))]
            ax.text(0, -0.04, "\n".join(text), transform=ax.transAxes, va="top", fontsize=11,
                    color=INK, linespacing=1.4, fontfamily=["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"])
        top = axes[row, 0].get_position().y1
        fig.text(0.02, top + 0.012, f"{title}  ({mask.sum():,} of {len(labels):,} test photos)",
                 fontsize=15, fontweight="bold", color=INK)
    level = "Uncovered photos" if covered == 0 else f"{covered}% covered photos"
    fig.text(0.02, 0.965, f"{level}: where the two models disagreed", fontsize=19,
             fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.012, f"Photos picked at random (seed {EXAMPLE_SEED}) from one of the 5 runs, "
             f"{SHOTS} example photos per breed. Photos cropped"
             + ("." if covered == 0 else f", grey block added.") + f"\nPhotos: {CREDIT}",
             fontsize=10.5, color=MUTED, linespacing=1.4)
    fig.savefig(path)
    plt.close(fig)
    both = int(((ijepa == labels) & (mae == labels)).sum())
    neither = int(((ijepa != labels) & (mae != labels)).sum())
    return [covered, both, *(int(m.sum()) for m in groups.values()), neither]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def cell(row, model):
    return f"{row[f'{model} mean']:.1f} ± {row[f'{model} std']:.1f}"


def write_page(summary, knn, counts, path):
    main = [[int(r["photos_per_breed"]), f"{int(r['covered'])}%", f"**{cell(r, 'I-JEPA')}**", cell(r, "MAE"),
             f"{r['gap mean']:.1f}"] for _, r in summary.iterrows()]
    scaled = knn[(knn["features"] == "scaled") & (knn["k"] == 5)]
    knn_rows = [[r["photos_per_breed"], f"{r['covered']}%", cell(r, "I-JEPA"), cell(r, "MAE")]
                for _, r in scaled.iterrows()]
    raw = knn[knn["features"] == "raw"]
    raw_range = {m: f"{raw[f'{m} mean'].min():.1f}–{raw[f'{m} mean'].max():.1f}%" for m in COLORS}
    path.write_text(f"""# Results

**On this task, I-JEPA's features beat MAE's at every setting. In the main test,
its lead grew as more of the photo was covered.**

Both models were used as downloaded, with no extra training. A logistic regression learned
37 cat and dog breeds from 5 or 10 labelled photos per breed, then named the breed in
{len(np.load(step5.ROOT / 'features/MAE_test.npz')['labels']):,} test photos.

![Accuracy against share of photo covered](chart.png)

## Main result: logistic regression

Accuracy (%), average ± standard deviation over 5 random picks of labelled photos.
Random guessing scores {CHANCE:.1f}%.

{table(["Labelled photos per breed", "Covered", "I-JEPA", "MAE", "I-JEPA lead (points)"], main)}

I-JEPA was ahead in all 5 picks in every row. Both models got the same labelled photos and
the same grey blocks. The setting C was chosen by cross-validation on the labelled photos only.

## Where the models disagreed

These examples come from one of the 5 picks, with 10 labelled photos per breed. They were
drawn at random with a fixed seed, not chosen by hand. Each group shows four photos, but
the groups are very different sizes:

{table(["Covered", "Both right", "Only I-JEPA right", "Only MAE right", "Both wrong"], [[f"{c[0]}%", *(f"{v:,}" for v in c[1:])] for c in counts])}

![Disagreements on uncovered photos](disagreements_uncovered.png)

![Disagreements on 50% covered photos](disagreements_50_covered.png)

## Secondary check: nearest neighbours

As a check that the result doesn't depend on logistic regression, each test photo was also
given the breed of its most similar labelled photos (cosine similarity). I-JEPA was ahead in
every case. With k=5 and scaled features, accuracy (%) was:

{table(["Labelled photos per breed", "Covered", "I-JEPA", "MAE"], knn_rows)}

Without scaling, I-JEPA scored {raw_range['I-JEPA']} and MAE only {raw_range['MAE']} across all settings.
MAE's features hold far more breed information than that suggests, so the scaled scores are the
fairer comparison. All results, including k=1, are in [knn_summary.csv](knn_summary.csv).

## Credits

Photos: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), O. M. Parkhi,
A. Vedaldi, A. Zisserman and C. V. Jawahar, "Cats and Dogs", CVPR 2012, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Copyright in the photos remains
with their original owners. The photos shown here were resized and cropped, and grey blocks were
added to some. The images in this folder that contain these photos are shared under the same licence.
""", encoding="utf-8")


def main():
    runs = pd.read_csv(RESULTS / "all_runs.csv")
    keys = ["photos_per_breed", "covered"]
    summary = summarise(runs, keys)
    knn = summarise(pd.read_csv(RESULTS / "knn_all_runs.csv"), ["features", "k"] + keys)
    make_chart(summary, RESULTS / "chart.png")
    predicted, names, labels, positions = predictions(runs)
    counts = [make_examples(predicted, names, labels, positions, c, RESULTS / f)
              for c, f in ((0, "disagreements_uncovered.png"), (50, "disagreements_50_covered.png"))]
    write_page(summary, knn, counts, RESULTS / "RESULTS.md")
    print("covered, both right, only I-JEPA, only MAE, both wrong:", counts)


if __name__ == "__main__":
    main()
