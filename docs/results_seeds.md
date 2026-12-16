# LP on the `novelty` split, mean ± std over seeds [0, 1, 2, 3, 4]

| Backbone | n | Sub seen (argmax) | Sub seen (w/ rejection) | Sub unseen (novel) | AUROC msp | AUROC energy | AUROC centroid | Proto 1-shot | Prior-shift argmax | Prior-shift EM |
|---|---|---|---|---|---|---|---|---|---|---|
| supervised | 5 | 96.7 ± 0.4 | 84.3 ± 4.6 | 82.0 ± 6.0 | 0.875 ± 0.056 | 0.891 ± 0.046 | 0.925 ± 0.038 | 96.4 ± 1.8 | 96.6 ± 0.3 | 97.5 ± 0.4 |
| dinov2 | 5 | 97.5 ± 0.8 | 87.0 ± 3.2 | 82.4 ± 6.9 | 0.892 ± 0.051 | 0.910 ± 0.040 | 0.902 ± 0.049 | 97.1 ± 1.8 | 97.2 ± 0.8 | 98.0 ± 0.6 |
| clip | 5 | 96.1 ± 1.2 | 73.3 ± 4.5 | 81.5 ± 4.8 | 0.852 ± 0.043 | 0.819 ± 0.064 | 0.834 ± 0.049 | 91.2 ± 3.1 | 95.7 ± 1.3 | 96.6 ± 1.2 |
