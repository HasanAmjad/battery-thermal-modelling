# Uneven cooling stress test of the stage 1 hybrid

Mean temperature RMSE [C] over 5 conditions per cell (layout x pattern). `true spread` = largest temperature difference between cells in the truth.

## Physics: known_cooling

|                              |   hybrid |   hybrid_ft |   hybrid_nomsg |   physics_only |   true spread C |
|:-----------------------------|---------:|------------:|---------------:|---------------:|----------------:|
| ('grid_2x3', 'cold_edge')    |    0.37  |       0.316 |          0.36  |          1.21  |            7.22 |
| ('grid_2x3', 'gradient_0.6') |    0.223 |       0.491 |          0.235 |          1.456 |            2.76 |
| ('grid_2x3', 'gradient_1.5') |    0.366 |       0.593 |          0.421 |          1.482 |            7.35 |
| ('grid_2x3', 'uniform')      |    0.201 |       0.474 |          0.201 |          1.451 |            0.43 |
| ('grid_3x4', 'cold_edge')    |    0.294 |       0.385 |          0.298 |          1.308 |            8.65 |
| ('grid_3x4', 'gradient_0.6') |    0.278 |       0.548 |          0.285 |          1.486 |            3.66 |
| ('grid_3x4', 'gradient_1.5') |    0.492 |       0.667 |          0.528 |          1.505 |            8.94 |
| ('grid_3x4', 'uniform')      |    0.232 |       0.527 |          0.231 |          1.482 |            1.05 |

Stage 1 hybrid learned heat vs true missing heat:

|                              |   heat_corr |   heat_rmse_W |
|:-----------------------------|------------:|--------------:|
| ('grid_2x3', 'cold_edge')    |       0.936 |         0.083 |
| ('grid_2x3', 'gradient_0.6') |       0.957 |         0.052 |
| ('grid_2x3', 'gradient_1.5') |       0.945 |         0.06  |
| ('grid_2x3', 'uniform')      |       0.959 |         0.051 |
| ('grid_3x4', 'cold_edge')    |       0.933 |         0.072 |
| ('grid_3x4', 'gradient_0.6') |       0.955 |         0.054 |
| ('grid_3x4', 'gradient_1.5') |       0.938 |         0.066 |
| ('grid_3x4', 'uniform')      |       0.958 |         0.051 |

Hybrid better than physics only in 40 of 40 trajectories.
Fine-tuned hybrid better than physics only in 38 of 40.

## Physics: assumed_uniform

|                              |   hybrid |   hybrid_ft |   hybrid_nomsg |   physics_only |   true spread C |
|:-----------------------------|---------:|------------:|---------------:|---------------:|----------------:|
| ('grid_2x3', 'cold_edge')    |    2.732 |       2.79  |          2.729 |          2.557 |            7.22 |
| ('grid_2x3', 'gradient_0.6') |    0.625 |       0.635 |          0.625 |          1.616 |            2.76 |
| ('grid_2x3', 'gradient_1.5') |    1.614 |       1.602 |          1.615 |          2.371 |            7.35 |
| ('grid_2x3', 'uniform')      |    0.201 |       0.248 |          0.201 |          1.451 |            0.43 |
| ('grid_3x4', 'cold_edge')    |    2.461 |       2.523 |          2.456 |          2.366 |            8.65 |
| ('grid_3x4', 'gradient_0.6') |    0.659 |       0.686 |          0.659 |          1.656 |            3.66 |
| ('grid_3x4', 'gradient_1.5') |    1.671 |       1.666 |          1.673 |          2.436 |            8.94 |
| ('grid_3x4', 'uniform')      |    0.232 |       0.323 |          0.231 |          1.482 |            1.05 |

Stage 1 hybrid learned heat vs true missing heat:

|                              |   heat_corr |   heat_rmse_W |
|:-----------------------------|------------:|--------------:|
| ('grid_2x3', 'cold_edge')    |       0.431 |         0.286 |
| ('grid_2x3', 'gradient_0.6') |       0.89  |         0.092 |
| ('grid_2x3', 'gradient_1.5') |       0.693 |         0.211 |
| ('grid_2x3', 'uniform')      |       0.959 |         0.051 |
| ('grid_3x4', 'cold_edge')    |       0.511 |         0.253 |
| ('grid_3x4', 'gradient_0.6') |       0.903 |         0.085 |
| ('grid_3x4', 'gradient_1.5') |       0.728 |         0.187 |
| ('grid_3x4', 'uniform')      |       0.958 |         0.051 |

Hybrid better than physics only in 34 of 40 trajectories.
Fine-tuned hybrid better than physics only in 34 of 40.
