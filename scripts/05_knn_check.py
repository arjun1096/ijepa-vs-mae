"""Robustness check: k-nearest neighbours with cosine similarity, no training at all.

Uses the same practice picks as step 5. Reported for the raw saved features and for
features scaled with the selected practice photos only (as in step 5).
k=5 is a majority vote; ties go to the tied breed with the highest total similarity.
"""
import importlib

import numpy as np
import pandas as pd

step5 = importlib.import_module("04_train_and_score")
K_VALUES = [1, 5]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def predict(similarity, labels, k):
    """similarity: (exam photos, practice photos). Returns one breed per exam photo."""
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    rows = np.arange(len(similarity))[:, None]
    votes = np.zeros((len(similarity), labels.max() + 1))
    totals = np.zeros_like(votes)
    np.add.at(votes, (rows, labels[nearest]), 1)
    np.add.at(totals, (rows, labels[nearest]), similarity[rows, nearest])
    totals[votes < votes.max(axis=1, keepdims=True)] = -np.inf
    return totals.argmax(axis=1)


def main():
    train = {m: np.load(step5.ROOT / f"features/{m}_trainval.npz") for m in step5.MODELS}
    test = {m: np.load(step5.ROOT / f"features/{m}_test.npz") for m in step5.MODELS}
    rows = []
    for m in step5.MODELS:
        labels, x_all = train[m]["labels"], train[m]["covered_0"].astype(np.float64)
        exam = {c: test[m][f"covered_{c}"].astype(np.float64) for c in step5.COVERED}
        exam_labels = test[m]["labels"]
        for shots in step5.SHOTS:
            for pick in range(step5.PICKS):
                chosen = step5.pick_photos(labels, shots, pick)
                x, y = x_all[chosen], labels[chosen]
                for version in ("raw", "scaled"):
                    mean, std = (x.mean(0), x.std(0)) if version == "scaled" else (0.0, 1.0)
                    practice = unit((x - mean) / std)
                    for covered in step5.COVERED:
                        similarity = unit((exam[covered] - mean) / std) @ practice.T
                        for k in K_VALUES:
                            accuracy = 100 * (predict(similarity, y, k) == exam_labels).mean()
                            rows.append(dict(features=version, k=k, photos_per_breed=shots,
                                             covered=covered, pick=pick, model=m, accuracy=accuracy))
    runs = pd.DataFrame(rows)
    runs.to_csv(step5.RESULTS / "knn_all_runs.csv", index=False, float_format="%.6g")

    keys = ["features", "k", "photos_per_breed", "covered"]
    summary = runs.groupby(keys + ["model"])["accuracy"].agg(["mean", "std"]).unstack()
    summary.columns = [f"{m} {stat}" for stat, m in summary.columns]
    wide = runs.pivot(index=keys + ["pick"], columns="model", values="accuracy")
    gap = (wide["I-JEPA"] - wide["MAE"]).groupby(level=keys)
    summary["gap mean"], summary["gap std"] = gap.mean(), gap.std()
    summary["I-JEPA wins"] = gap.apply(lambda g: int((g > 0).sum()))
    summary.to_csv(step5.RESULTS / "knn_summary.csv", float_format="%.2f")
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
