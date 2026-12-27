"""Step 5: train a logistic regression on each model's features and score it.

Both models get the same practice photos in every pick. Scaling and the choice of C
use only those selected practice photos; exam photos are used once, for the score.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ["I-JEPA", "MAE"]
SHOTS = [5, 10]
PICKS = 5
COVERED = [0, 25, 50]
C_OPTIONS = np.logspace(-6, 2, 17)  # same list for both models


def pick_photos(labels, shots, pick):
    """Random photos per breed. The 5-photo pick is the first half of the 10-photo one."""
    rng = np.random.default_rng(pick)
    chosen = [rng.permutation(np.flatnonzero(labels == b))[:shots] for b in np.unique(labels)]
    return np.concatenate(chosen)


def fit(x, y, pick):
    # The scaler sits inside the pipeline, so each fold is scaled using its own training part.
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": C_OPTIONS},
        cv=StratifiedKFold(5, shuffle=True, random_state=pick),
        n_jobs=4,
    )
    return search.fit(x, y)


def main():
    train = {m: np.load(ROOT / f"features/{m}_trainval.npz") for m in MODELS}
    test = {m: np.load(ROOT / f"features/{m}_test.npz") for m in MODELS}
    rows = []
    for shots in SHOTS:
        for pick in range(PICKS):
            for m in MODELS:
                labels = train[m]["labels"]
                chosen = pick_photos(labels, shots, pick)
                search = fit(train[m]["covered_0"][chosen], labels[chosen], pick)
                c = search.best_params_["logisticregression__C"]
                for covered in COVERED:
                    accuracy = search.score(test[m][f"covered_{covered}"], test[m]["labels"])
                    rows.append(dict(model=m, photos_per_breed=shots, pick=pick, covered=covered,
                                     C=c, cv_accuracy=100 * search.best_score_,
                                     accuracy=100 * accuracy))
                if c in (C_OPTIONS[0], C_OPTIONS[-1]):
                    print(f"WARNING: {m} chose C={c}, at the edge of the list")
                print(f"{shots} per breed, pick {pick}, {m}: C={c:.2g}, "
                      + ", ".join(f"{r['accuracy']:.1f}" for r in rows[-3:]), flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "all_runs.csv", index=False, float_format="%.6g")

    keys = ["photos_per_breed", "covered"]
    summary = runs.groupby(keys + ["model"])["accuracy"].agg(["mean", "std"]).unstack()
    summary.columns = [f"{m} {stat}" for stat, m in summary.columns]
    # Same photos for both models, so compare them pick by pick.
    wide = runs.pivot(index=keys + ["pick"], columns="model", values="accuracy")
    gap = (wide["I-JEPA"] - wide["MAE"]).groupby(level=keys)
    summary["gap mean"], summary["gap std"] = gap.mean(), gap.std()
    summary["I-JEPA wins"] = gap.apply(lambda g: int((g > 0).sum()))
    summary.to_csv(RESULTS / "summary.csv", float_format="%.2f")
    print(summary.round(1).to_string())


if __name__ == "__main__":
    warnings.simplefilter("always", ConvergenceWarning)
    main()
