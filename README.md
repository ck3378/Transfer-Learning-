# COMS 4776 Final Project — Transfer Learning Under Hierarchical Distribution Shift

Alex Gu (ag5174), Charvi Keswani (ck3378), Tanmay Agarwal (ta2830). Team *Neural Prime*.
The final report's LaTeX source is in [`report_final/`](report_final/) (earlier drafts: `report/`, `report_merged/`,
`report_tanmay/`).

## Report section → code
| Report | Code |
|---|---|
| Sec. 4.2, backbone × strategy matrix | `run.py`, `wise_ft.py`, `analyze_runs.py` |
| Sec. 4.3, feature drift and centroid gap | `distortion.py` |
| v1–v11 (leaderboard versions) | `knn_super.py`, `imagenet_gate.py`, `learned_gate.py`, `clip_gate.py`, `final_gate.py`, `cluster_vote.py`, `self_train.py` |
| v4b (heads retrained on all 87 subclasses) | `fusion_submission.py --heads all --sub_rule energy` |
| v12b, synthetic shift set | `synth_data.py`, `synth_eval.py`, `synth_variants.py` |
| v12, open-vocabulary cluster voting | `lb/` (see `lb/README.md`) |
| App. A, subclass novelty scores and fusion (Table 9) | `subclass_novelty.py` |
| Figures | `report/make_figures.py` |

Large artifacts (cached features, checkpoints, per-run results, submission CSVs) are not in the repo; `run.py` and
`extract_features.py` regenerate them from the course images (`train_images.zip`, `test_images.zip`).

## Layout
```
run.py               # one experiment end to end (lp | ft | lpft):  python run.py --backbone clip --strategy lp --split novelty ...
wise_ft.py           # WiSE-FT weight interpolation between an LP and an FT/LP-FT run (eval only)
make_submission.py   # leaderboard CSV for a finished run (writes the file only; doesn't submit)
analysis.py          # proposal metrics: nearest-centroid prototypes for novel subclasses, label-shift (prior) eval + EM
analyze_runs.py      # builds the 3 x 4 backbone x strategy matrix + WiSE-FT curve from finished runs
distortion.py        # why the matrix looks the way it does: feature drift after FT, centroid geometry vs AUROC
# superclass rejection beyond the head scores (see "Superclass gates" below)
knn_super.py         # kNN superclass score (Sun et al. 2022); also applies the gate / mask rules and writes a CSV
imagenet_gate.py     # probability mass of an ImageNet-1k classifier on bird/dog/reptile classes
learned_gate.py      # logistic regression on gate + kNN signals, CIFAR-100 as outside images (outlier exposure)
clip_gate.py final_gate.py   # CLIP ViT-L/14 zero-shot gate and the combined rule (test-informed, see docstrings)
cluster_vote.py      # transductive: cluster train + test features, decide per cluster
subclass_novelty.py  # subclass novelty scores (kNN, Mahalanobis, ImageNet share) + logistic-regression fusion
fusion_submission.py # submission CSV: ImageNet superclass gate + subclass rule, heads refit on all 87 subclasses
data.py model.py extract_features.py train.py evaluate.py   # pipeline pieces
tests/         # fast unit tests, no GPU or weights needed:  python -m pytest tests -q
splits/        # saved validation splits (committed — everyone uses the same ones)
data/          # CSVs + our synthetic set committed; course image zips + extracted images are gitignored
docs/          # proposal, result tables and figures
```
Gitignored, and kept on the shared Drive `NNDL_Project/` instead: `features/`, `checkpoints/`, `results/`, `submissions/`.

## Validation splits
| `--split` | Val contains | Used for |
|---|---|---|
| `random` | 10% of every subclass, no novel classes | naive baseline; can't tune novelty thresholds |
| `novelty` | 4 whole held-out subclasses per superclass (relabeled novel) + 10% of the rest | main model selection; tunes the subclass threshold |
| `loso_bird` / `loso_dog` / `loso_reptile` | as `novelty`, plus one whole superclass held out (relabeled novel) | tunes/evaluates the superclass threshold |

## Proposal → code
| Proposal item | Where |
|---|---|
| Dual-head model, $\mathcal{L} = \mathcal{L}_{CE}(\hat y_{sup}, y_{sup}) + \lambda \mathcal{L}_{CE}(\hat y_{sub}, y_{sub})$ | `model.py` (`Heads`), `train.py`, `--lam` |
| Backbones: supervised ViT-B/16, DINOv2 ViT-B/14, CLIP ViT-B/16 | `model.py` `BACKBONES` |
| LP / FT / LP-FT | `run.py --strategy` `lp`, `ft`, `lpft` |
| WiSE-FT $\theta_\alpha = (1-\alpha)\theta_0 + \alpha\theta_{FT}$ | `wise_ft.py` ($\theta_0$ = pretrained backbone + LP heads) |
| Held-out unseen subclasses | `--split novelty` (and `loso_*` for a held-out superclass) |
| Nearest-centroid prototype classification of novel subclasses | `analysis.prototype_accuracy` (1- and 5-shot, features only) |
| Shifted class priors | `analysis.prior_shift_eval`: Dirichlet(0.5) resampling of val, argmax vs EM prior adaptation (Saerens et al. 2002) |
| Seen superclass / subclass accuracy | `evaluate.evaluate_heads` |
| 3 × 4 matrix | `analyze_runs.py` → `results_matrix.md`, `wise_curve.png` |

## Novelty rejection (evaluate.py)
Every run computes three known-ness scores per head (max-softmax, energy, cosine to the nearest class centroid),
fits temperature scaling, a two-level rejection threshold (super then sub), and a novel-class probability
p_novel = sigmoid((tau - s)/t) on val. Reported numbers are **2-fold cross-fit** (fit on half of val, measured on
the other half), so they are never tuned on the images they're measured on. The `novelty` split has no novel
superclass, so `--super_q_from_loso` transfers the superclass threshold from the LOSO runs as a rejection rate.

**What the test set probably looks like.** Solving the baseline's leaderboard numbers (overall = w·seen + (1−w)·unseen)
gives about 28% novel-superclass images, about 51% novel subclasses of known superclasses, and only about 21% seen subclasses.
Our thresholds, tuned only on our own validation splits, predict 79–81% novel subclass on the real test images, which agrees.

## 3 × 4 matrix: backbone × adaptation strategy
`novelty` split, seed 0, validation, % (AUROC is 0–1). Regenerate with `analyze_runs.py`; full table in
[`docs/results_matrix.md`](docs/results_matrix.md). FT and LP-FT here are **5 epochs, batch 32, on a Mac (MPS)**, not the
10-epoch Colab setting, and this is one seed with 540 seen val images (one image = 0.19 points), so differences
under about 1 point are noise.

| Backbone | Strategy | Sub acc seen (argmax) | Sub seen (w/ rejection) | Sub unseen (novel) | AUROC sub | Proto 1-shot (novel) | Proto 5-shot (novel) | NCM seen | Prior-shift argmax | Prior-shift EM |
|---|---|---|---|---|---|---|---|---|---|---|
| scratch | LP | 68.33 | 34.63 | 85.11 | 0.6804 | 38.65 | 57.6 | 39.26 | 67.14 | 71.79 |
| scratch | FT | 92.59 | 75.74 | 82.67 | 0.8705 | 86.05 | 96.24 | 92.41 | 92.62 | 95.02 |
| supervised | LP | 96.67 | 82.78 | 84.56 | 0.9469 | 99.37 | 99.77 | 93.7 | 96.84 | 98.15 |
| supervised | FT | 98.33 | 89.26 | 87.22 | 0.9603 | 99.66 | 99.92 | 97.22 | 98.29 | 98.76 |
| supervised | LP-FT | 98.7 | 89.07 | 82.78 | 0.947 | 99.68 | 99.88 | 96.48 | 98.75 | 98.83 |
| supervised | WiSE(FT, α=0.5) | 98.52 | 89.07 | 85.11 | 0.9563 | 99.71 | 99.9 | 96.67 | 98.63 | 98.75 |
| supervised | WiSE(LP-FT, α=0.5) | 98.89 | 88.33 | 83.89 | 0.948 | 99.67 | 99.86 | 95.93 | 99.04 | 98.97 |
| dinov2 | LP | 97.78 | 89.07 | 81.67 | 0.9084 | 99.52 | 99.98 | 95.74 | 97.76 | 98.37 |
| dinov2 | FT | 99.07 | 90.93 | 84.33 | 0.9287 | 99.54 | 99.87 | 98.7 | 98.85 | 99.0 |
| dinov2 | LP-FT | 98.7 | 88.33 | 84.11 | 0.9165 | 99.76 | 99.99 | 98.33 | 98.84 | 99.01 |
| dinov2 | WiSE(FT, α=0.5) | 98.89 | 90.37 | 84.44 | 0.9231 | 99.68 | 99.98 | 97.59 | 98.85 | 99.08 |
| dinov2 | WiSE(LP-FT, α=0.5) | 98.52 | 89.44 | 84.78 | 0.9224 | 99.8 | 100.0 | 97.22 | 98.51 | 98.85 |
| clip | LP | 97.41 | 73.52 | 82.56 | 0.8456 | 94.19 | 99.04 | 92.22 | 97.12 | 97.8 |
| clip | FT | 98.7 | 92.22 | 84.33 | 0.9298 | 98.23 | 99.56 | 97.96 | 98.19 | 98.7 |
| clip | LP-FT | 98.89 | 84.63 | 84.56 | 0.9039 | 98.36 | 99.77 | 97.22 | 98.77 | 98.92 |
| clip | WiSE(FT, α=0.5) | 97.96 | 86.85 | 81.33 | 0.898 | 98.61 | 99.6 | 97.22 | 97.59 | 98.42 |
| clip | WiSE(LP-FT, α=0.5) | 98.7 | 82.78 | 83.44 | 0.8873 | 98.14 | 99.65 | 96.67 | 98.61 | 99.06 |

Columns: *argmax* never predicts novel; *w/ rejection* and *unseen* use the tuned novelty threshold (2-fold cross-fit);
*Proto* = few-shot nearest-centroid accuracy among the 12 held-out subclasses, features only;
*Prior-shift* = seen-subclass accuracy when val is resampled with Dirichlet(0.5) class priors, without and with EM prior adaptation.

![WiSE-FT curves](docs/wise_curve.png)

What the numbers say (all subject to the caveats above):
- **Fine-tuning helps seen classes a little** (+1 to +2 points argmax subclass accuracy for every backbone) and helps
  novelty rejection most for CLIP (AUROC 0.85 → 0.93, seen accuracy with rejection 73.5 → 92.2 under FT).
- **No feature distortion shows up on this split.** Prototype accuracy on the held-out subclasses does not drop after
  FT or LP-FT; for CLIP it rises (1-shot 94.2 → 98.2). Kumar et al.'s LP-FT > FT ordering is not reproduced:
  plain FT is as good or better on the rejection metrics. A likely reason is that the held-out subclasses come from
  the same image generator and the same three superclasses, so they are a mild shift.
- **WiSE-FT at α = 0.5 does not beat its endpoints**; the curves are close to monotone in α.
- **Prior shift costs little, and EM prior adaptation recovers part of it**: +0.1 to +1.3 points on average.
- α = 0 reproduces LP and α = 1 reproduces the fine-tuned model on argmax accuracy, as it must.
- **From-scratch CNN reference** (`--backbone scratch`, 40 epochs): 92.6% seen subclass accuracy, so the task is
  learnable without pretraining, but its novelty detection (AUROC 0.87) and its features for unseen subclasses
  (1-shot prototype 86%) are clearly behind every pretrained backbone. The "LP" row for scratch is a linear probe on
  the *random* network, a floor.

### How much do these numbers move between seeds?
LP only (cheap), 5 seeds; each seed holds out a different set of 12 subclasses. Full table: [`docs/results_seeds.md`](docs/results_seeds.md).

| Backbone | n | Sub seen (argmax) | Sub seen (w/ rejection) | Sub unseen (novel) | AUROC msp | AUROC energy | AUROC centroid | Proto 1-shot | Prior-shift argmax | Prior-shift EM |
|---|---|---|---|---|---|---|---|---|---|---|
| supervised | 5 | 96.7 ± 0.4 | 84.3 ± 4.6 | 82.0 ± 6.0 | 0.875 ± 0.056 | 0.891 ± 0.046 | 0.925 ± 0.038 | 96.4 ± 1.8 | 96.6 ± 0.3 | 97.5 ± 0.4 |
| dinov2 | 5 | 97.5 ± 0.8 | 87.0 ± 3.2 | 82.4 ± 6.9 | 0.892 ± 0.051 | 0.910 ± 0.040 | 0.902 ± 0.049 | 97.1 ± 1.8 | 97.2 ± 0.8 | 98.0 ± 0.6 |
| clip | 5 | 96.1 ± 1.2 | 73.3 ± 4.5 | 81.5 ± 4.8 | 0.852 ± 0.043 | 0.819 ± 0.064 | 0.834 ± 0.049 | 91.2 ± 3.1 | 95.7 ± 1.3 | 96.6 ± 1.2 |

The held-out-class metrics (rejection accuracy, AUROC) vary by 3–7 points / 0.04–0.06 AUROC across seeds, far more than
argmax accuracy (about 1 point). So in the single-seed matrix above, only large gaps are trustworthy: CLIP-LP's low seen
accuracy under rejection, pretrained vs scratch, and the EM gain (about +0.9 points in every seed average). Which novelty
score is best is **not** stable across seeds, except that centroid is best for the supervised ViT on average.

## Why the matrix looks this way (`distortion.py`)
Full table: [`docs/results_distortion.md`](docs/results_distortion.md). Figure: `docs/distortion.png`.

- **FT does move the features more than LP-FT, as Kumar et al. predict**: mean cosine drift on training images is
  0.28 / 0.31 / 0.39 (supervised / DINOv2 / CLIP) after FT against 0.12 / 0.15 / 0.14 after LP-FT.
- **But the drift is almost the same on held-out subclasses as on training images** (e.g. 0.26 vs 0.28), so the
  train/held-out mismatch that causes Kumar et al.'s OOD drop is small here. That is the checked reason why LP-FT
  doesn't beat FT on this split: the features move, but they move together.
- **Rejection quality follows one geometric quantity.** `gap_sd` = how much closer seen val images are to their
  nearest trained centroid than held-out images are, in pooled standard deviations. Over 21 models (3 backbones ×
  5 LP seeds, plus the 6 fine-tuned models) its rank correlation with the best-score subclass AUROC is 0.96.
- **CLIP LP is the weakest at rejection because its trained classes are packed closer together** (seen margin 0.14
  against 0.26–0.28 for the other two). FT raises CLIP's margin to 0.37, which is where its AUROC gain comes from.
- **Seed variance is variance in which subclasses are held out**: `near seen` barely changes between seeds
  (±0.01) while `near novel` ranges over 0.44–0.57 for DINOv2.

## Superclass gates
The head scores confuse "new breed of a known animal" with "new animal". These scripts replace the superclass
rejection rule only; the subclass rule is unchanged. Each docstring states what is tuned on and what it assumes.

| Script | Rule | Uses beyond our training set |
|---|---|---|
| `knn_super.py` | cosine to the k-th nearest training feature, threshold from the LOSO splits | nothing |
| `imagenet_gate.py` | ImageNet-1k head's mass on bird/dog/reptile classes < 0.5 | ImageNet label vocabulary |
| `learned_gate.py` | logistic regression on three gate masses + kNN similarity | CIFAR-100 as outside images |
| `clip_gate.py`, `final_gate.py` | CLIP ViT-L/14 zero-shot vocabulary, combined with the gates above | **test-informed** (pterosaur prompts) |
| `cluster_vote.py` | k-means over train + test features, one decision per cluster | unlabeled test images (transductive) |

## Linear-probe detail (seed 0, val, cross-fit)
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
# 3 x 4 matrix + WiSE curve from everything in <dir>
python analyze_runs.py --out <dir> --root data --backbones scratch supervised dinov2 clip --seeds 0 1 2 3 4
# no-transfer reference: small CNN from scratch
python run.py --backbone scratch --split novelty --root data --out <dir>
python run.py --backbone scratch --strategy ft --ft_epochs 40 --ft_lr_backbone 1e-3 --split novelty --root data --out <dir>
```
On an Apple-silicon Mac, `--device mps --ft_epochs 5 --ft_batch_size 32` takes about 25 minutes per FT run.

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
