# COMS 4776 Final Project — Transfer Learning Under Hierarchical Distribution Shift

Team: Alex Gu (ag5174), Charvi Keswani (ck3378), Tanmay Agarwal (ta2830)
Mentor TA: Vaishnavi Kannan
**Final report + code due: Dec 18 (moved from Dec 14; confirm exact time on Gradescope).**

## How to work with Alex
- Alex is learning PyTorch through this project. Explain what each piece of code does and why, not just what changed.
- Write math in LaTeX when explaining.
- When there's a real choice (library, design), lay out the options with tradeoffs and let Alex pick.

## The task
Images (64×64) of birds, dogs, reptiles. Predict a superclass and a subclass for each.
Test set contains **novel subclasses** and a **novel superclass**, which must be labeled "novel".
Class proportions also differ between train and test.

Grading is on the methods explored and the quality of analysis, NOT leaderboard rank.
Leaderboard metrics: super/sub accuracy (overall, seen, unseen) + super/sub **cross-entropy**.
**Max 10 graded leaderboard submissions per team (raised from 5; ~4–5 used as of Dec 18)** — do comparisons on local validation.

### Baseline to beat (CLIP ViT-B/32, from the competition PDF)
| | Super acc | Sub acc |
|---|---|---|
| Overall | 80.42 | 13.10 |
| Seen | 99.14 | 60.75 |
| Unseen | 32.91 | 0.24 |
| Cross-entropy | 1.36 | 4.44 |
Seen superclass accuracy is already ~99%; the real target is novel performance and CE.

## Data format (verified against the files, Dec 10)
- `train_data.csv`: columns `image`, `superclass_index`, `subclass_index`, `description` — **6,288 rows**
  (bird 1850, dog 2084, reptile 2354; 29 subclasses per superclass, 49–102 images each).
  `description` is the image's generation prompt ("nature photograph of a dog, specifically a Maltese…") → images
  are likely synthetic; usable as CLIP text prompts.
- `superclass_mapping.csv`, `subclass_mapping.csv`: index → class name. Novel = **superclass 3, subclass 87** (confirmed).
- `train_images.zip` → `train_images/`; `test_images.zip` → `test_images/` (11,180 files, `0.jpg`…). Both zips contain
  `__MACOSX/._*.jpg` junk — exclude when unzipping.
- `example_test_predictions.csv` (2023) has 12,377 rows — from an older test set, don't use it as a format/size check.
- Submission CSV: `image`, `superclass_index`, `subclass_index`, **hard labels only** (leaderboard site confirms).
  So leaderboard CE is computed from our hard predictions — calibration/p_novel can't affect it.
  Calibration + CE remain a *local validation* analysis. Open question for TA: how is CE computed from hard labels?
- Leaderboard scoring (starter notebook last cell): "seen" super acc includes novel-sub-in-known-super images, so
  rejecting those at the super level costs seen accuracy.

## Experimental design
Two independent variables, everything else held fixed:
1. **Backbone** (all ViT-B, 768-dim features, so heads are identical):
   - Supervised ViT-B/16 (ImageNet labels) — timm `vit_base_patch16_224`
   - DINOv2 ViT-B/14 (self-supervised) — torch.hub `dinov2_vitb14`
   - CLIP ViT-B/16 (image-text) — open_clip, use the 768-dim features *before* the projection layer
2. **Transfer strategy**:
   - LP: backbone frozen, train heads only (cache features once)
   - FT: everything trained; backbone lr ~1e-5, heads ~1e-3
   - LP-FT: LP first, then FT starting from the trained heads
   - WiSE-FT: θ_α = (1−α)·θ_LP + α·θ_FT, heads included, α ∈ {0, 0.1, …, 1}. Evaluation only, no training.
     (For CLIP, interpolating from a zero-shot text head is an optional variant.)

Model: shared backbone → z ∈ R^768 → two linear heads: super (3 known classes), sub (87 known classes).
Loss: L = CE_super + λ·CE_sub.
**Novel is produced by rejection, not by a 4th/88th output** (no novel training examples exist).

### Novelty + calibration (mentor's top concern)
- Scores: max-softmax, energy, distance to nearest seen-class centroid in z-space. Compute all three every run.
- Two-level rule: if super score crosses τ_super → super = novel AND sub = novel; else check τ_sub.
- Temperature scaling fit on validation.
- Probability for novel (for CE): p_novel = sigmoid((τ − s(x))/t); known classes get (1 − p_novel)·p̂(c). Tune τ, t on validation.

### Validation split (also an experiment for the report)
**Status: `random`, `novelty` (4 held-out subclasses per superclass) and `loso_<super>` (also one held-out superclass)
are implemented in branch `tanmay/novelty-ft-pipeline` (PR pending Alex's review). The CIFAR outside-image proxy
is NOT implemented; LOSO is used as the novel-superclass proxy instead.**
- Starter code uses a random 90/10 split — contains no novel images, can't tune thresholds. Keep it as the "naive" condition.
- Novelty-aware split: hold out whole subclasses within the 3 superclasses, plus a novel-superclass proxy
  (outside images, e.g. CIFAR non-animal classes). Optional check: leave-one-superclass-out.
- Save the split to a file; all teammates must use the identical split.

### Build-up order (each step = one row in the results table)
0. Starter CNN from scratch (no transfer reference)
1. CLIP LP + argmax + random split → should roughly reproduce the baseline (sanity check)
2. + novelty-aware split + rejection + temperature scaling
3. Supervised ViT and DINOv2 under LP
4. FT, LP-FT, WiSE-FT across backbones
5. Novelty score comparison

## Code layout
Working now: `run.py` → features → split → train (lp / ft / lpft) → argmax metrics + novelty report → results JSON.
```
data.py             # ImageDataset, get_transform / get_train_transform, get_split() [random, novelty, loso_*]  — IMPLEMENTED
model.py            # BACKBONES registry (clip, dinov2, supervised, scratch CNN) → (module, spec); Heads (with standardization buffers); DualHeadModel  — IMPLEMENTED
extract_features.py # frozen backbone → <out>/features/<bb>_<train|test>.pt  — IMPLEMENTED
train.py            # train_linear_probe, finetune (FT / LP-FT, resumable checkpoints)  — IMPLEMENTED (FT only smoke-tested on CPU)
evaluate.py         # leaderboard metrics; MSP/energy/centroid scores, temperature scaling, two-level rejection, p_novel, cross-fit report  — IMPLEMENTED
run.py              # CLI --backbone --strategy {lp,ft,lpft} --split --seed --root --out [--limit] [--super_q_from_loso]  — IMPLEMENTED
wise_ft.py          # WiSE-FT interpolation + per-alpha evaluation  — IMPLEMENTED (smoke-tested)
make_submission.py  # leaderboard CSV from a run's heads + posthoc params  — IMPLEMENTED
analysis.py         # proposal metrics: novel-subclass prototype (nearest-centroid) acc, prior-shift eval + EM  — IMPLEMENTED
analyze_runs.py     # 3x4 backbone x strategy matrix + WiSE curve from finished runs  — IMPLEMENTED
distortion.py       # feature drift after FT (cosine, CKA) + centroid geometry vs subclass AUROC  — IMPLEMENTED
knn_super.py imagenet_gate.py learned_gate.py clip_gate.py final_gate.py cluster_vote.py   # superclass gates (Charvi), see README
tests/              # pytest unit tests (splits, calibration, rejection rules, interpolation, CSV format)
colab_runner.ipynb  # setup + connection test + baseline cell
```
Local smoke test: `.venv/bin/python run.py --backbone clip --root data --out /tmp/smoke --limit 200 --epochs 20`
CLIP must load as `ViT-B-16-quickgelu` (OpenAI weights use QuickGELU; plain `ViT-B-16` silently mismatches).
Conventions:
- Code in GitHub; data, cached features, checkpoints, results on shared Google Drive (`NNDL_Project/`).
- One JSON result per run (no shared CSV — avoids concurrent-write loss). Save the full config with each result.
- Checkpoint every epoch to Drive (Colab disconnects). Copy images to local disk at session start.
- Training runs on Colab GPU; local machine is for writing/testing code (use a tiny subset / CPU for smoke tests).

## Known starter-notebook issues (don't copy)
- `Normalize(mean=0, std=1)` is a no-op; use each backbone's pretraining mean/std.
- Random val split, argmax can never output novel.
- Loss averaged by `i` instead of `i+1`; Trainer uses global `device`/`optimizer`; test batch size 1.
- Final cell scores against `test_data.csv`, which we don't have.

## Report requirements (handout)
NeurIPS 2026 style, 4–6 pages + references. Must include: equations/algorithm box (LP-FT box planned),
honest strengths/weaknesses, labeled figures/tables, enough detail to reproduce, related work,
**contributions of each team member**, and the code to reproduce experiments.
Key citations: Yosinski 2014, Kornblith 2019, Kumar 2022 (LP-FT), Dosovitskiy 2021 (ViT),
Oquab 2024 (DINOv2), Radford 2021 (CLIP), Wortsman 2022 (WiSE-FT), Guo 2017 (calibration),
Hendrycks & Gimpel 2017 (MSP), Liu 2020 (energy).

## Team split
Not decided yet — don't assume who owns which file. (An earlier draft assigned files; Alex said it was wrong.)
