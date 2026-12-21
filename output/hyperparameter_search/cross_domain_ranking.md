# Cross-domain hyperparameter search

Selection is on the real inner rooms. Each variant is scored once on the untouched outer target under the listed test profile. Lower is better.

| profile | variant | metric | n | mean | se | constant | gain | count MAE | count Acc | selected config |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| real | resnet_count | avg_mae | 3 | 1.0857 | 0.0750 | - | - | 1.0857 | 0.3134 | lr=0.003 weight_decay=0.0001 batch_size=16 |
| real | amar_count | avg_mae | 3 | 1.2047 | 0.1526 | - | - | 1.2047 | 0.3670 | lr=0.0012 weight_decay=0.0001 batch_size=16 |
| real | that | avg_mean_error_m | 3 | 2.0318 | 0.1220 | 1.8878 | -0.1440 | - | - | lr=0.003 weight_decay=0.0 batch_size=32 |
| real | resnet1d | avg_mean_error_m | 3 | 2.0937 | 0.0924 | 1.8878 | -0.2059 | - | - | lr=0.003 weight_decay=0.0001 batch_size=16 |
| real | coords | avg_position_error_m | 3 | 5.2603 | 1.0855 | 4.0829 | -1.1774 | 1.3241 | 0.3009 | lr=0.0012 weight_decay=0.0 batch_size=32 |
| real | density_resnet1d | avg_position_error_m | 3 | 5.3305 | 1.4484 | 4.0829 | -1.2476 | 1.3649 | 0.2969 | lr=0.003 weight_decay=0.0001 batch_size=32 |
| real | coords_resnet1d | avg_position_error_m | 3 | 5.8990 | 1.2168 | 4.0829 | -1.8161 | 1.4889 | 0.2469 | lr=0.003 weight_decay=0.0 batch_size=16 |
| real | density | avg_position_error_m | 3 | 5.9094 | 1.5382 | 4.0829 | -1.8266 | 1.6335 | 0.2122 | lr=0.0003 weight_decay=0.0001 batch_size=16 |
| real | amar | avg_total_error | 3 | 2.0448 | 0.0922 | - | - | - | 0.5917 | lr=0.0012 weight_decay=0.0 batch_size=32 |

## Best within each test profile and metric family

- **real / count**: `resnet_count` (avg_mae 1.0857 +/- 0.0750)
- **real / position_m**: `that` (avg_mean_error_m 2.0318 +/- 0.1220)
- **real / set_total_error**: `amar` (avg_total_error 2.0448 +/- 0.0922)

`real`: `position_m` is metres; `set_total_error` counts set mistakes. They are different scales, so there is no cross-family winner.

## Best count within each test profile (count-capable variants)

- **real**: `resnet_count` (count MAE 1.0857, count Acc 0.3134; position 1.0857 avg_mae)

Not ranked (missing/incomplete): real:density_dem, real:density_dem_resnet1d, real:amar_thatv
