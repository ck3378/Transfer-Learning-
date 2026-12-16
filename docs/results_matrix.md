# 3 x 4 matrix — `novelty` split, seed 0

All numbers are % on the validation split, recomputed with identical post-hoc settings. Rejection columns: 2-fold cross-fit, best of MSP/energy/centroid by mean(seen, unseen). Proto = few-shot nearest-centroid accuracy among the held-out subclasses (features only, no head). Prior-shift = seen-subclass accuracy under Dirichlet(0.5) resampled class priors, mean of 50 draws.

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
