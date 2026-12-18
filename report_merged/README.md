# Merged report

`main.tex` here starts from Charvi's draft in `report/` (her files are not changed) and adds:

- Section 6, "Why the matrix looks this way": feature drift after fine-tuning and the centroid gap (`distortion.py`), with `figures/fig6_distortion.pdf`.
- Appendix tables for drift / CKA, the five-seed LP results and the subclass score fusion.
- Matching edits to the abstract, introduction, discussion and contribution list.

`figures/fig1`–`fig5` and `wise_curve.png` are copies of Charvi's figures. `report_tanmay/` is the separate matrix-and-analysis draft.

Build: `tectonic main.tex` or `pdflatex main.tex` (twice).
