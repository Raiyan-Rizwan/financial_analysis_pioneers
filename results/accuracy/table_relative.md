Relative target: 12460 (window, stock) test rows, 47.9% beat the index

| method | accuracy | Δ vs best constant | balanced acc | AUC | within-fold AUC | folds beating constant |
|---|---|---|---|---|---|---|
| majority | 0.494 | -0.026 | 0.482 | 0.482 | 0.500 | 0/15 |
| reversal5 | 0.504 | -0.017 | 0.505 | 0.505 | 0.509 | 6/15 |
| momentum60 | 0.508 | -0.013 | 0.505 | 0.505 | 0.503 | 5/15 |
| pooled_lr_rel | 0.507 | -0.014 | 0.498 | 0.482 | 0.490 | 7/15 |
| pooled_hgb_rel | 0.497 | -0.024 | 0.487 | 0.480 | 0.493 | 3/15 |
