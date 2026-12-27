# Guessing meaning or redrawing pixels?

Two AI models learned about images by filling in hidden parts of photos:

- **[I-JEPA](https://arxiv.org/abs/2301.08243)** guesses the *meaning* of the hidden parts.
- **[MAE](https://arxiv.org/abs/2111.06377)** redraws the hidden *pixels*.

**The question:** which one gives more useful features for recognising pet breeds from only a few
labelled photos, and what happens when part of the photo is covered?

**The answer here:** I-JEPA, in every test. Its lead grew as more of the photo was covered.

<img src="results/chart.png" alt="Line chart of accuracy with 10 labelled photos per breed. I-JEPA scores 80%, 76% and 60% with 0%, 25% and 50% of the photo covered. MAE scores 69%, 56% and 26%. Random guessing is 2.7%." width="480">

## Results

Accuracy (%) on 3,669 test photos of 37 cat and dog breeds, shown as the average ± standard
deviation over 5 random picks of labelled photos. Random guessing scores 2.7%.

| Labelled photos per breed | Covered | I-JEPA | MAE |
|---|---|---|---|
| 5 | 0% | **74.9 ± 1.2** | 56.3 ± 1.0 |
| 5 | 25% | **71.2 ± 1.5** | 44.2 ± 1.2 |
| 5 | 50% | **56.8 ± 1.4** | 19.0 ± 3.8 |
| 10 | 0% | **80.2 ± 0.7** | 69.4 ± 0.6 |
| 10 | 25% | **75.7 ± 1.1** | 56.0 ± 1.0 |
| 10 | 50% | **60.1 ± 2.4** | 25.7 ± 4.5 |

The [full results page](results/RESULTS.md) has example photos, including ones only MAE got right,
and a second check using nearest neighbours.

## How it works

1. Take two ready-made models of the same size (ViT-Huge) and leave them unchanged:
   [`facebook/ijepa_vith14_1k`](https://huggingface.co/facebook/ijepa_vith14_1k) and
   [`facebook/vit-mae-huge`](https://huggingface.co/facebook/vit-mae-huge).
2. Turn each photo into 1,280 numbers by averaging the model's 256 patch features. MAE's random
   masking is turned off, so both models see the whole photo.
3. Train a logistic regression on 5 or 10 labelled photos per breed.
4. Score it on the official test photos: uncovered, then with a grey block over 25% or 50%.

Both models get the same labelled photos and the same grey blocks. Test photos are never used to
choose settings.

## Run it

You need Python 3.12, an NVIDIA GPU and about 6 GB of downloads (models and photos), plus PyTorch.
This was run on Windows with a 6 GB RTX 3050. In PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python scripts\01_get_data.py          # download the photos
.venv\Scripts\python scripts\02_check_models.py      # download and check the models
.venv\Scripts\python scripts\03_extract_features.py  # about 16 minutes; can be stopped and resumed
.venv\Scripts\python scripts\04_train_and_score.py   # main results
.venv\Scripts\python scripts\05_knn_check.py         # second check
.venv\Scripts\python scripts\06_present.py           # chart, example photos and results page
```

## Limits

- **This is one test, not a verdict.** It compares two specific models on one dataset. They also
  differ in training details, so the gap may not come only from meaning versus pixels.
- **The models were not fine-tuned.** Fine-tuning retrains the whole model and is where MAE is known
  to do well. The result could be different there.
- **Neither model was new to pets.** Both were pretrained on ImageNet, without its labels. It contains
  many dog breeds and a few cat breeds.
- **I changed I-JEPA's colour scaling.** The Hugging Face default (0.5) differs from the authors'
  original code, so I used the original ImageNet values, which MAE also uses. I did not test the default.
- **The 50% scores are the least certain.** The logistic regression was tuned on a few uncovered photos,
  and its best setting varied a lot between picks.
- **The grey block lands at random.** Sometimes it hides the animal's face, sometimes mostly background.

## Credits and licences

- **Code:** [MIT](LICENSE). This does not cover the photos or models below.
- **Photos:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), Parkhi et al., 2012,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Copyright stays with the original owners.
  Images in `results/` that contain these photos were cropped, some had grey blocks added, and they are
  shared under the same licence.
- **Models:** I-JEPA is CC BY-NC 4.0 (non-commercial use only) and MAE is Apache 2.0. Neither is included here.
