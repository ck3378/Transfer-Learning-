# COMS 4776 Final Project — Transfer Learning Under Hierarchical Distribution Shift

Alex Gu (ag5174), Charvi Keswani (ck3378), Tanmay Agarwal (ta2830). Due **Mon Dec 14, 2:00 pm**.
Full plan and conventions: [`CLAUDE.md`](CLAUDE.md).

## Layout
```
run.py               # one experiment end to end (lp | ft | lpft):  python run.py --backbone clip --strategy lp --split novelty ...
wise_ft.py           # WiSE-FT weight interpolation between an LP and an FT/LP-FT run (eval only)
make_submission.py   # leaderboard CSV for a finished run (writes the file only; doesn't submit)
data.py model.py extract_features.py train.py evaluate.py   # pipeline pieces
tests/         # fast unit tests, no GPU or weights needed:  python -m pytest tests -q
splits/        # saved validation splits (committed — everyone uses the same ones)
data/          # CSVs committed; image zips + extracted images are gitignored (get them from Drive)
docs/          # handout, competition spec, proposal
reference/     # original starter notebook (don't copy its bugs — see CLAUDE.md)
```
Gitignored, and kept on the shared Drive `NNDL_Project/` instead: `features/`, `checkpoints/`, `results/`, `submissions/`.

## Validation splits
| `--split` | Val contains | Used for |
|---|---|---|
| `random` | 10% of every subclass, no novel classes | naive baseline; can't tune novelty thresholds |
| `novelty` | 4 whole held-out subclasses per superclass (relabeled novel) + 10% of the rest | main model selection; tunes the subclass threshold |
| `loso_bird` / `loso_dog` / `loso_reptile` | as `novelty`, plus one whole superclass held out (relabeled novel) | tunes/evaluates the superclass threshold |

## Novelty rejection (evaluate.py)
Every run computes three known-ness scores per head (max-softmax, energy, cosine to the nearest class centroid),
fits temperature scaling, a two-level rejection threshold (super then sub), and a novel-class probability
p_novel = sigmoid((tau - s)/t) on val. Reported numbers are **2-fold cross-fit** (fit on half of val, measured on
the other half), so they are never tuned on the images they're measured on. The `novelty` split has no novel
superclass, so `--super_q_from_loso` transfers the superclass threshold from the LOSO runs as a rejection rate.

**What the test set probably looks like.** Solving the baseline's leaderboard numbers (overall = w·seen + (1−w)·unseen)
gives about 28% novel-superclass images, about 51% novel subclasses of known superclasses, and only about 21% seen subclasses.
Our thresholds, tuned only on our own validation splits, predict 79–81% novel subclass on the real test images, which agrees.

## Results so far (linear probe, seed 0, val, cross-fit)
`novelty` split. Bold = score `run.py` picked for that backbone.

| Backbone | Score | AUROC sub | Seen sub | Unseen sub | CE sub (novel-aware) |
|---|---|---|---|---|---|
| clip | msp | 0.854 | 73.15 | 81.33 | 0.572 |
| clip | **energy** | 0.846 | 72.59 | 83.78 | 0.499 |
| clip | centroid | 0.861 | 66.67 | 86.89 | 0.506 |
| dinov2 | msp | 0.888 | 80.0 | 85.11 | 0.533 |
| dinov2 | **energy** | 0.908 | 87.59 | 83.33 | 0.385 |
| dinov2 | centroid | 0.894 | 76.48 | 79.22 | 0.453 |
| supervised | msp | 0.869 | 86.67 | 76.56 | 0.626 |
| supervised | energy | 0.895 | 82.22 | 83.22 | 0.427 |
| supervised | **centroid** | 0.947 | 77.78 | 89.11 | 0.346 |

Superclass AUROC on the LOSO splits (held-out bird / dog / reptile). MSP collapses to chance on some folds
because with only 2 trained superclasses the softmax saturates; energy and centroid don't:

| Backbone | MSP | Energy | Centroid |
|---|---|---|---|
| clip | 0.95 / 0.99 / 0.51 | 1.00 / 0.99 / 0.97 | 0.99 / 0.99 / 0.98 |
| dinov2 | 0.98 / 0.51 / 0.84 | 1.00 / 0.96 / 0.86 | 1.00 / 0.91 / 0.84 |
| supervised | 0.94 / 0.81 / 0.42 | 0.95 / 0.92 / 0.72 | 0.97 / 0.94 / 0.75 |

For comparison, argmax (the starter / baseline approach) scores 0% on every unseen column by construction.

## Reproducing
```bash
# LP: seconds per run once features are cached (CPU is fine)
for sp in random loso_bird loso_dog loso_reptile; do for bb in clip dinov2 supervised; do
  python run.py --backbone $bb --split $sp --root data --out <dir>; done; done
for bb in clip dinov2 supervised; do
  python run.py --backbone $bb --split novelty --root data --out <dir> --super_q_from_loso
  python make_submission.py --run ${bb}_lp_novelty_s0 --out <dir>; done
# FT / LP-FT / WiSE-FT: GPU (Colab). Run the matching lp run first; lpft starts from its heads.
python run.py --backbone dinov2 --strategy lpft --split novelty --root data --out <dir>
python wise_ft.py --backbone dinov2 --ft_strategy lpft --split novelty --root data --out <dir> --save_alphas 0.5
```

## Setup
Local (writing code + CPU smoke tests):
```bash
git clone <repo-url> && cd NNDL_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
cd data && unzip -q train_images.zip -x '__MACOSX/*' && unzip -q test_images.zip -x '__MACOSX/*'
```
Colab (real training): mount Drive, clone the repo, `pip install -r requirements.txt`, copy the zips from
Drive to `/content/data` and unzip them there (local disk is much faster than reading from Drive), then `python run.py --root /content/data ...`.

## Git workflow
- `main` should always run. Work on a branch (`alex/train-lp`), open a PR, and have someone glance at it before merging.
- Pull often (`git pull --rebase`). Each of us owns different files, so conflicts should be rare.
- Don't commit data, checkpoints, or results. Results go to Drive as one JSON per run.
