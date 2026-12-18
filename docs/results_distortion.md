# Feature drift and centroid geometry — `novelty` split

## 1. How far did fine-tuning move the features?

drift = mean 1 − cos(pretrained feature, fine-tuned feature) of the same image; CKA = linear CKA between the two feature matrices (1 = unchanged up to rotation). Kumar et al. (2022) predict FT > LP-FT and train > held-out.

| Backbone | Strategy | Seed | drift train | drift val seen | drift val novel | CKA train | CKA val novel |
|---|---|---|---|---|---|---|---|
| supervised | FT | 0 | 0.281 | 0.282 | 0.260 | 0.885 | 0.956 |
| supervised | LP-FT | 0 | 0.119 | 0.119 | 0.115 | 0.926 | 0.965 |
| supervised | FT | 1 | 0.273 | 0.271 | 0.236 | 0.886 | 0.961 |
| supervised | LP-FT | 1 | 0.133 | 0.138 | 0.124 | 0.917 | 0.958 |
| dinov2 | FT | 0 | 0.305 | 0.301 | 0.255 | 0.869 | 0.969 |
| dinov2 | LP-FT | 0 | 0.149 | 0.148 | 0.141 | 0.920 | 0.978 |
| dinov2 | FT | 1 | 0.293 | 0.291 | 0.274 | 0.876 | 0.964 |
| dinov2 | LP-FT | 1 | 0.142 | 0.143 | 0.140 | 0.926 | 0.975 |
| clip | FT | 0 | 0.389 | 0.387 | 0.378 | 0.707 | 0.868 |
| clip | LP-FT | 0 | 0.140 | 0.139 | 0.137 | 0.860 | 0.919 |
| clip | FT | 1 | 0.355 | 0.356 | 0.331 | 0.736 | 0.875 |
| clip | LP-FT | 1 | 0.130 | 0.131 | 0.121 | 0.860 | 0.918 |

## 2. Centroid geometry and novelty detection

near = cosine to the nearest trained-class centroid (standardized, L2-normalized features). gap_sd = (near seen − near novel) / pooled std. margin = own-centroid cosine minus best other, seen val images. Fisher = between/within scatter of the held-out subclasses among themselves.

| Backbone | Strategy | Seed | near seen | near novel | gap_sd | margin seen | Fisher (novel) | AUROC centroid | AUROC best score |
|---|---|---|---|---|---|---|---|---|---|
| supervised | LP | 0 | 0.850 | 0.554 | 2.19 | 0.261 | 2.09 | 0.946 | 0.947 |
| supervised | FT | 0 | 0.802 | 0.457 | 2.52 | 0.398 | 1.55 | 0.952 | 0.960 |
| supervised | LP-FT | 0 | 0.793 | 0.474 | 2.35 | 0.339 | 1.50 | 0.943 | 0.947 |
| supervised | LP | 1 | 0.846 | 0.515 | 2.94 | 0.253 | 2.21 | 0.972 | 0.973 |
| supervised | FT | 1 | 0.805 | 0.442 | 3.24 | 0.386 | 1.58 | 0.980 | 0.988 |
| supervised | LP-FT | 1 | 0.780 | 0.421 | 3.13 | 0.319 | 1.32 | 0.976 | 0.979 |
| supervised | LP | 2 | 0.840 | 0.643 | 1.36 | 0.270 | 2.75 | 0.868 | 0.870 |
| supervised | LP | 3 | 0.840 | 0.598 | 1.88 | 0.260 | 2.25 | 0.912 | 0.913 |
| supervised | LP | 4 | 0.854 | 0.602 | 2.07 | 0.273 | 2.02 | 0.924 | 0.924 |
| dinov2 | LP | 0 | 0.787 | 0.510 | 1.85 | 0.277 | 1.94 | 0.894 | 0.908 |
| dinov2 | FT | 0 | 0.843 | 0.529 | 2.19 | 0.447 | 2.16 | 0.928 | 0.931 |
| dinov2 | LP-FT | 0 | 0.792 | 0.483 | 2.19 | 0.350 | 1.78 | 0.928 | 0.930 |
| dinov2 | LP | 1 | 0.794 | 0.441 | 2.89 | 0.270 | 1.45 | 0.972 | 0.975 |
| dinov2 | FT | 1 | 0.845 | 0.466 | 3.77 | 0.428 | 1.85 | 0.993 | 0.997 |
| dinov2 | LP-FT | 1 | 0.798 | 0.446 | 3.33 | 0.333 | 1.50 | 0.983 | 0.984 |
| dinov2 | LP | 2 | 0.783 | 0.568 | 1.39 | 0.288 | 1.79 | 0.846 | 0.890 |
| dinov2 | LP | 3 | 0.783 | 0.540 | 1.73 | 0.280 | 1.71 | 0.872 | 0.906 |
| dinov2 | LP | 4 | 0.797 | 0.525 | 2.17 | 0.287 | 1.51 | 0.926 | 0.926 |
| clip | LP | 0 | 0.796 | 0.647 | 1.40 | 0.140 | 1.57 | 0.861 | 0.861 |
| clip | FT | 0 | 0.851 | 0.613 | 2.02 | 0.370 | 2.05 | 0.920 | 0.930 |
| clip | LP-FT | 0 | 0.831 | 0.635 | 1.75 | 0.257 | 1.96 | 0.910 | 0.913 |
| clip | LP | 1 | 0.796 | 0.642 | 1.70 | 0.133 | 1.58 | 0.898 | 0.919 |
| clip | FT | 1 | 0.851 | 0.595 | 2.78 | 0.359 | 2.00 | 0.969 | 0.982 |
| clip | LP-FT | 1 | 0.835 | 0.614 | 2.53 | 0.246 | 1.97 | 0.961 | 0.961 |
| clip | LP | 2 | 0.794 | 0.691 | 0.97 | 0.145 | 1.81 | 0.781 | 0.802 |
| clip | LP | 3 | 0.790 | 0.672 | 1.10 | 0.137 | 1.66 | 0.792 | 0.822 |
| clip | LP | 4 | 0.797 | 0.679 | 1.22 | 0.141 | 1.56 | 0.836 | 0.873 |

Spearman correlation between gap_sd and the best-score subclass AUROC over these 27 models: **0.98**.
