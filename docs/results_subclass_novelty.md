# Subclass novelty scores — `novelty` split, LP heads, mean ± std over seeds [0, 1, 2, 3, 4]

2-fold cross-fit on validation. *Seen* = seen-subclass images kept and classified correctly; *Unseen* = held-out-subclass images rejected; *Est. test* = 0.29·seen + 0.71·unseen, the mix of seen vs novel subclasses among known-superclass test images implied by the leaderboard. AUROC: P(seen scores above novel).
Rows below the line use the ImageNet-1k label head (label-vocabulary overlap), not just transferred features.

## dinov2  (argmax seen acc, no rejection: 97.5 ± 0.7)

| Score | AUROC | Seen | Unseen | Est. test |
|---|---|---|---|---|
| msp | 0.892 ± 0.046 | 80.9 ± 2.7 | 83.0 ± 9.1 | 82.4 ± 7.0 |
| energy | 0.910 ± 0.036 | 85.0 ± 3.5 | 81.9 ± 6.6 | 82.8 ± 5.4 |
| centroid | 0.902 ± 0.044 | 82.3 ± 10.1 | 80.2 ± 7.6 | 80.8 ± 5.9 |
| knn_class | 0.879 ± 0.056 | 87.4 ± 2.6 | 73.4 ± 10.5 | 77.5 ± 7.6 |
| knn_global | 0.875 ± 0.054 | 88.6 ± 1.7 | 70.4 ± 11.2 | 75.7 ± 7.4 |
| mahalanobis | 0.899 ± 0.046 | 86.9 ± 3.0 | 75.5 ± 7.9 | 78.8 ± 5.7 |
| *— label-overlap —* | | | | |
| in1k_gate | 0.864 ± 0.035 | 76.6 ± 4.5 | 80.2 ± 6.2 | 79.2 ± 4.6 |
| fusion | 0.936 ± 0.025 | 85.7 ± 3.6 | 87.1 ± 4.1 | 86.7 ± 3.7 |
| fusion+gate | 0.953 ± 0.019 | 88.0 ± 4.1 | 85.2 ± 5.4 | 86.1 ± 4.0 |
| in1k_gate@0.5 | – | 77.4 ± 2.1 | 78.4 ± 8.3 | 78.1 ± 5.5 |

## supervised  (argmax seen acc, no rejection: 96.7 ± 0.3)

| Score | AUROC | Seen | Unseen | Est. test |
|---|---|---|---|---|
| msp | 0.875 ± 0.050 | 80.8 ± 5.9 | 80.8 ± 7.2 | 80.8 ± 6.0 |
| energy | 0.891 ± 0.042 | 85.3 ± 3.2 | 79.2 ± 6.3 | 81.0 ± 5.3 |
| centroid | 0.925 ± 0.034 | 81.2 ± 7.8 | 85.0 ± 4.0 | 83.9 ± 3.8 |
| knn_class | 0.919 ± 0.037 | 81.9 ± 5.4 | 83.6 ± 4.4 | 83.1 ± 4.1 |
| knn_global | 0.918 ± 0.035 | 81.3 ± 5.1 | 83.0 ± 2.7 | 82.5 ± 3.3 |
| mahalanobis | 0.911 ± 0.030 | 78.6 ± 5.0 | 85.1 ± 2.6 | 83.2 ± 2.9 |
| *— label-overlap —* | | | | |
| in1k_gate | 0.864 ± 0.035 | 76.0 ± 4.3 | 80.2 ± 6.2 | 79.0 ± 4.5 |
| fusion | 0.941 ± 0.032 | 85.9 ± 4.2 | 84.8 ± 5.9 | 85.1 ± 5.4 |
| fusion+gate | 0.956 ± 0.020 | 86.0 ± 4.6 | 86.8 ± 5.8 | 86.6 ± 4.5 |
| in1k_gate@0.5 | – | 76.8 ± 2.2 | 78.4 ± 8.3 | 77.9 ± 5.4 |

## clip  (argmax seen acc, no rejection: 96.1 ± 1.1)

| Score | AUROC | Seen | Unseen | Est. test |
|---|---|---|---|---|
| msp | 0.852 ± 0.038 | 71.2 ± 4.9 | 82.7 ± 3.5 | 79.3 ± 3.7 |
| energy | 0.819 ± 0.058 | 70.8 ± 5.4 | 78.9 ± 5.5 | 76.6 ± 5.4 |
| centroid | 0.834 ± 0.044 | 70.1 ± 2.8 | 79.9 ± 4.8 | 77.0 ± 3.7 |
| knn_class | 0.787 ± 0.046 | 70.2 ± 2.7 | 70.5 ± 8.2 | 70.4 ± 5.1 |
| knn_global | 0.758 ± 0.042 | 67.2 ± 3.1 | 68.2 ± 7.5 | 67.9 ± 4.7 |
| mahalanobis | 0.756 ± 0.039 | 62.3 ± 4.7 | 75.1 ± 6.4 | 71.3 ± 4.3 |
| *— label-overlap —* | | | | |
| in1k_gate | 0.864 ± 0.035 | 75.2 ± 3.3 | 80.5 ± 6.3 | 78.9 ± 4.6 |
| fusion | 0.869 ± 0.051 | 75.7 ± 3.0 | 82.3 ± 5.9 | 80.4 ± 4.9 |
| fusion+gate | 0.930 ± 0.022 | 82.3 ± 3.9 | 86.7 ± 3.1 | 85.4 ± 2.9 |
| in1k_gate@0.5 | – | 76.2 ± 2.0 | 78.4 ± 8.3 | 77.8 ± 5.5 |

