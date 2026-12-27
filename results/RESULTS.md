# Results

**On this task, I-JEPA's features beat MAE's at every setting. In the main test,
its lead grew as more of the photo was covered.**

Both models were used as downloaded, with no extra training. A logistic regression learned
37 cat and dog breeds from 5 or 10 labelled photos per breed, then named the breed in
3,669 test photos.

![Accuracy against share of photo covered](chart.png)

## Main result: logistic regression

Accuracy (%), average ± standard deviation over 5 random picks of labelled photos.
Random guessing scores 2.7%.

| Labelled photos per breed | Covered | I-JEPA | MAE | I-JEPA lead (points) |
|---|---|---|---|---|
| 5 | 0% | **74.9 ± 1.2** | 56.3 ± 1.0 | 18.6 |
| 5 | 25% | **71.2 ± 1.5** | 44.2 ± 1.2 | 27.0 |
| 5 | 50% | **56.8 ± 1.4** | 19.0 ± 3.8 | 37.8 |
| 10 | 0% | **80.2 ± 0.7** | 69.4 ± 0.6 | 10.9 |
| 10 | 25% | **75.7 ± 1.1** | 56.0 ± 1.0 | 19.7 |
| 10 | 50% | **60.1 ± 2.4** | 25.7 ± 4.5 | 34.4 |

I-JEPA was ahead in all 5 picks in every row. Both models got the same labelled photos and
the same grey blocks. The setting C was chosen by cross-validation on the labelled photos only.

## Where the models disagreed

These examples come from one of the 5 picks, with 10 labelled photos per breed. They were
drawn at random with a fixed seed, not chosen by hand. Each group shows four photos, but
the groups are very different sizes:

| Covered | Both right | Only I-JEPA right | Only MAE right | Both wrong |
|---|---|---|---|---|
| 0% | 2,259 | 664 | 274 | 472 |
| 50% | 701 | 1,437 | 159 | 1,372 |

![Disagreements on uncovered photos](disagreements_uncovered.png)

![Disagreements on 50% covered photos](disagreements_50_covered.png)

## Secondary check: nearest neighbours

As a check that the result doesn't depend on logistic regression, each test photo was also
given the breed of its most similar labelled photos (cosine similarity). I-JEPA was ahead in
every case. With k=5 and scaled features, accuracy (%) was:

| Labelled photos per breed | Covered | I-JEPA | MAE |
|---|---|---|---|
| 5 | 0% | 65.6 ± 1.8 | 39.9 ± 0.6 |
| 5 | 25% | 63.2 ± 1.6 | 30.2 ± 1.1 |
| 5 | 50% | 50.5 ± 2.2 | 12.2 ± 1.8 |
| 10 | 0% | 69.8 ± 1.4 | 46.2 ± 0.6 |
| 10 | 25% | 67.2 ± 1.0 | 35.2 ± 0.8 |
| 10 | 50% | 53.2 ± 1.6 | 13.8 ± 2.0 |

Without scaling, I-JEPA scored 48.1–71.7% and MAE only 3.8–10.8% across all settings.
MAE's features hold far more breed information than that suggests, so the scaled scores are the
fairer comparison. All results, including k=1, are in [knn_summary.csv](knn_summary.csv).

## Credits

Photos: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), O. M. Parkhi,
A. Vedaldi, A. Zisserman and C. V. Jawahar, "Cats and Dogs", CVPR 2012, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Copyright in the photos remains
with their original owners. The photos shown here were resized and cropped, and grey blocks were
added to some. The images in this folder that contain these photos are shared under the same licence.
