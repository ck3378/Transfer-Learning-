# COMS 4776 Final Project — Transfer Learning Under Hierarchical Distribution Shift

Alex Gu (ag5174), Charvi Keswani (ck3378), Tanmay Agarwal (ta2830). Due **Mon Dec 14, 2:00 pm**.
Full plan and conventions: [`CLAUDE.md`](CLAUDE.md).

## Layout
```
run.py               # one experiment end to end: python run.py --backbone clip --strategy lp --root data --out <dir>
data.py model.py extract_features.py train.py evaluate.py   # pipeline pieces (LP baseline working)
wise_ft.py make_submission.py                               # stubs, not implemented yet
splits/        # saved validation splits (committed — everyone uses the same one)
data/          # CSVs committed; image zips + extracted images are gitignored (get them from Drive)
docs/          # handout, competition spec, proposal
reference/     # original starter notebook (don't copy its bugs — see CLAUDE.md)
```
Gitignored, and kept on the shared Drive `NNDL_Project/` instead: `features/`, `checkpoints/`, `results/`, `submissions/`.

## Setup
Local (writing code + CPU smoke tests):
```bash
git clone <repo-url> && cd NNDL_Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd data && unzip -q train_images.zip -x '__MACOSX/*' && unzip -q test_images.zip -x '__MACOSX/*'
```
Colab (real training): mount Drive, clone the repo, `pip install -r requirements.txt`, copy the zips from
Drive to `/content/data` and unzip them there (local disk is much faster than reading from Drive), then `python run.py --root /content/data ...`.

## Git workflow
- `main` should always run. Work on a branch (`alex/train-lp`), open a PR, and have someone glance at it before merging.
- Pull often (`git pull --rebase`). Each of us owns different files, so conflicts should be rare.
- Don't commit data, checkpoints, or results. Results go to Drive as one JSON per run.
