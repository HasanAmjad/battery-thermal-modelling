# Baselines: results tables

Temperature RMSE [C], all cells, 30 s grid. Mean over trajectories, then mean ± std over 3 seeds (models without training: one value).

## Stage 1

|                                                    | val           | test_layout   | test_full      |
|:---------------------------------------------------|:--------------|:--------------|:---------------|
| Physics only                                       | 1.439         | 1.506         | 1.576          |
| Physics + entropic model (1 curve)                 | 0.940         | 1.018         | 1.770          |
| Physics + entropic model (charge/discharge curves) | 0.588         | 0.613         | 1.515          |
| Hybrid, no graph (message layer removed)           | 0.907 ± 0.027 | 0.885 ± 0.049 | 1.281 ± 0.089  |
| Hybrid, no graph (same network, self messages)     | 0.194 ± 0.025 | 0.194 ± 0.026 | 1.611 ± 0.176  |
| Hybrid, graph (ours)                               | 0.187 ± 0.016 | 0.183 ± 0.026 | 1.611 ± 0.125  |
| Neural ODE, no physics, no graph                   | 4.002 ± 0.120 | 4.335 ± 0.494 | 15.168 ± 0.397 |
| Neural ODE, no physics, graph                      | 0.408 ± 0.011 | 0.453 ± 0.015 | 15.569 ± 1.312 |
| GRU, no physics                                    | 0.126 ± 0.004 | 0.169 ± 0.007 | 8.884 ± 0.868  |
| GNN-GRU, no physics                                | 0.163 ± 0.053 | 0.209 ± 0.033 | 13.051 ± 1.898 |
| Oracle (physics + true heat)                       | 0.000         | 0.000         | 0.017          |

### Unseen layouts (test_layout)

|                                                    | grid_2x4      | grid_3x4      | row_8         |
|:---------------------------------------------------|:--------------|:--------------|:--------------|
| Physics only                                       | 1.515         | 1.538         | 1.465         |
| Physics + entropic model (1 curve)                 | 1.025         | 1.046         | 0.981         |
| Physics + entropic model (charge/discharge curves) | 0.618         | 0.630         | 0.591         |
| Hybrid, no graph (message layer removed)           | 0.886 ± 0.049 | 0.894 ± 0.047 | 0.875 ± 0.051 |
| Hybrid, no graph (same network, self messages)     | 0.187 ± 0.030 | 0.224 ± 0.041 | 0.170 ± 0.010 |
| Hybrid, graph (ours)                               | 0.171 ± 0.032 | 0.199 ± 0.049 | 0.178 ± 0.010 |
| Neural ODE, no physics, no graph                   | 4.404 ± 0.494 | 4.603 ± 0.494 | 3.998 ± 0.494 |
| Neural ODE, no physics, graph                      | 0.413 ± 0.023 | 0.565 ± 0.029 | 0.380 ± 0.012 |
| GRU, no physics                                    | 0.151 ± 0.010 | 0.261 ± 0.012 | 0.097 ± 0.009 |
| GNN-GRU, no physics                                | 0.198 ± 0.022 | 0.311 ± 0.033 | 0.117 ± 0.047 |
| Oracle (physics + true heat)                       | 0.000         | 0.000         | 0.000         |

### Learned / modelled extra heat vs true missing heat

|                                                    | val corr       | test_layout corr   | test_full corr   | val RMSE [W]   | test_layout RMSE [W]   | test_full RMSE [W]   |
|:---------------------------------------------------|:---------------|:-------------------|:-----------------|:---------------|:-----------------------|:---------------------|
| Physics + entropic model (1 curve)                 | 0.936          | 0.942              | 0.727            | 0.095          | 0.108                  | 0.389                |
| Physics + entropic model (charge/discharge curves) | 0.955          | 0.964              | 0.752            | 0.067          | 0.068                  | 0.362                |
| Hybrid, no graph (message layer removed)           | 0.327 ± 0.013  | 0.902 ± 0.007      | 0.694 ± 0.004    | 0.139 ± 0.001  | 0.159 ± 0.003          | 0.350 ± 0.002        |
| Hybrid, no graph (same network, self messages)     | 0.961 ± 0.003  | 0.952 ± 0.004      | 0.688 ± 0.030    | 0.046 ± 0.003  | 0.059 ± 0.002          | 0.344 ± 0.016        |
| Hybrid, graph (ours)                               | 0.962 ± 0.001  | 0.951 ± 0.005      | 0.683 ± 0.027    | 0.046 ± 0.002  | 0.059 ± 0.002          | 0.346 ± 0.013        |
| Neural ODE, no physics, no graph                   | -0.811 ± 0.010 | -0.836 ± 0.006     | -0.426 ± 0.014   | 0.249 ± 0.011  | 0.282 ± 0.019          | 0.449 ± 0.005        |
| Neural ODE, no physics, graph                      | 0.024 ± 0.158  | 0.123 ± 0.094      | -0.353 ± 0.048   | 0.230 ± 0.001  | 0.351 ± 0.003          | 0.437 ± 0.008        |
| Oracle (physics + true heat)                       | 1.000          | 1.000              | 1.000            | 0.000          | 0.000                  | 0.000                |

## Uneven cooling (known per-cell cooling, trained on stage 1)

|                                                    | uniform       | gradient_0.6   | gradient_1.5   | cold_edge     |
|:---------------------------------------------------|:--------------|:---------------|:---------------|:--------------|
| Physics only                                       | 1.471         | 1.476          | 1.498          | 1.263         |
| Physics + entropic model (1 curve)                 | 0.948         | 0.954          | 0.989          | 0.782         |
| Physics + entropic model (charge/discharge curves) | 0.630         | 0.634          | 0.658          | 0.520         |
| Hybrid, no graph (message layer removed)           | 0.928 ± 0.034 | 0.933 ± 0.035  | 0.972 ± 0.040  | 0.861 ± 0.040 |
| Hybrid, no graph (same network, self messages)     | 0.224 ± 0.029 | 0.280 ± 0.041  | 0.544 ± 0.092  | 0.324 ± 0.026 |
| Hybrid, graph (ours)                               | 0.212 ± 0.034 | 0.255 ± 0.042  | 0.476 ± 0.087  | 0.347 ± 0.013 |
| Neural ODE, no physics, no graph                   | 4.427 ± 0.311 | 4.518 ± 0.310  | 5.015 ± 0.310  | 3.416 ± 0.217 |
| Neural ODE, no physics, graph                      | 0.512 ± 0.043 | 0.821 ± 0.031  | 1.788 ± 0.027  | 2.407 ± 0.041 |
| GRU, no physics                                    | 0.223 ± 0.011 | 0.359 ± 0.017  | 0.919 ± 0.016  | 1.484 ± 0.096 |
| GNN-GRU, no physics                                | 0.270 ± 0.016 | 0.433 ± 0.053  | 1.039 ± 0.128  | 1.805 ± 0.712 |
| Oracle (physics + true heat)                       | 0.000         | 0.000          | 0.000          | 0.000         |

|                                                    | grid_2x3      | grid_3x4      |
|:---------------------------------------------------|:--------------|:--------------|
| Physics only                                       | 1.404         | 1.450         |
| Physics + entropic model (1 curve)                 | 0.898         | 0.939         |
| Physics + entropic model (charge/discharge curves) | 0.597         | 0.624         |
| Hybrid, no graph (message layer removed)           | 0.913 ± 0.036 | 0.934 ± 0.036 |
| Hybrid, no graph (same network, self messages)     | 0.319 ± 0.039 | 0.367 ± 0.054 |
| Hybrid, graph (ours)                               | 0.303 ± 0.031 | 0.342 ± 0.051 |
| Neural ODE, no physics, no graph                   | 4.169 ± 0.279 | 4.519 ± 0.295 |
| Neural ODE, no physics, graph                      | 1.360 ± 0.009 | 1.403 ± 0.022 |
| GRU, no physics                                    | 0.710 ± 0.019 | 0.782 ± 0.013 |
| GNN-GRU, no physics                                | 0.849 ± 0.204 | 0.924 ± 0.189 |
| Oracle (physics + true heat)                       | 0.000         | 0.000         |

## Coupling scenario (unknown 6x conduction, known uneven cooling, unseen layouts)

|                                                | uniform       | gradient_0.6   | gradient_1.5   | cold_edge     | grid_2x4      | grid_3x4      | row_8         | all           |
|:-----------------------------------------------|:--------------|:---------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Physics only                                   | 1.393         | 1.408          | 1.527          | 1.260         | 1.416         | 1.438         | 1.337         | 1.397         |
| Hybrid, no graph (message layer removed)       | 2.950 ± 0.184 | 3.186 ± 0.191  | 4.336 ± 0.232  | 2.619 ± 0.145 | 3.307 ± 0.183 | 3.487 ± 0.185 | 3.025 ± 0.197 | 3.273 ± 0.188 |
| Hybrid, no graph (same network, self messages) | 0.778 ± 0.064 | 0.799 ± 0.059  | 0.913 ± 0.064  | 1.014 ± 0.111 | 0.922 ± 0.053 | 0.949 ± 0.051 | 0.757 ± 0.044 | 0.876 ± 0.048 |
| Hybrid, graph (ours)                           | 0.619 ± 0.075 | 0.637 ± 0.075  | 0.727 ± 0.077  | 0.822 ± 0.102 | 0.730 ± 0.076 | 0.766 ± 0.078 | 0.609 ± 0.063 | 0.701 ± 0.072 |
| Hybrid, graph (sum messages)                   | 0.521 ± 0.102 | 0.535 ± 0.098  | 0.607 ± 0.084  | 0.849 ± 0.143 | 0.657 ± 0.108 | 0.716 ± 0.116 | 0.511 ± 0.107 | 0.628 ± 0.101 |
| Oracle (physics + true heat)                   | 0.000         | 0.000          | 0.000          | 0.000         | 0.000         | 0.000         | 0.000         | 0.000         |

|                                                | heat corr     | heat RMSE [W]   |
|:-----------------------------------------------|:--------------|:----------------|
| Hybrid, no graph (message layer removed)       | 0.292 ± 0.015 | 0.281 ± 0.008   |
| Hybrid, no graph (same network, self messages) | 0.904 ± 0.008 | 0.111 ± 0.005   |
| Hybrid, graph (ours)                           | 0.962 ± 0.004 | 0.077 ± 0.006   |
| Hybrid, graph (sum messages)                   | 0.955 ± 0.005 | 0.077 ± 0.004   |
| Oracle (physics + true heat)                   | 1.000         | 0.000           |

## Inference time (CPU, 1 thread, grid_3x4 1C discharge, ~1 h simulated)

| model                                                         |   step_s |   steps |   net_calls_per_step |   rollout_ms |   ms_per_step |   ms_per_simulated_hour |   rmse_C_this_traj |
|:--------------------------------------------------------------|---------:|--------:|---------------------:|-------------:|--------------:|------------------------:|-------------------:|
| Physics only, 10 s step                                       |       10 |     340 |                    4 |       85.229 |         0.251 |                  90.243 |              1.738 |
| Physics + entropic model (charge/discharge curves), 10 s step |       10 |     340 |                    4 |      140.602 |         0.414 |                 148.873 |              0.955 |
| Oracle (physics + true heat), 10 s step                       |       10 |     340 |                    4 |      110.669 |         0.325 |                 117.179 |              0     |
| Hybrid, no graph (same network, self messages), 10 s step     |       10 |     340 |                    4 |      273.462 |         0.804 |                 289.548 |              0.269 |
| Hybrid, graph (ours), 10 s step                               |       10 |     340 |                    4 |      273.277 |         0.804 |                 289.353 |              0.232 |
| Hybrid, graph (ours), 30 s step                               |       30 |     113 |                    4 |       90.984 |         0.805 |                  96.336 |              0.232 |
| Neural ODE, no physics, graph, 10 s step                      |       10 |     340 |                    4 |      291.519 |         0.857 |                 308.668 |              0.718 |
| GRU, no physics, 30 s step                                    |       30 |     113 |                    1 |        5.44  |         0.048 |                   5.76  |              0.442 |
| GNN-GRU, no physics, 30 s step                                |       30 |     113 |                    1 |       13.924 |         0.123 |                  14.743 |              0.527 |

Trainable parameters: Hybrid, graph (ours) 1505, Hybrid, graph (sum messages) 1505, Hybrid, no graph (message layer removed) 1505, Hybrid, no graph (same network, self messages) 1505, Neural ODE, no physics, graph 5057, Neural ODE, no physics, no graph 5057, GRU, no physics 13889, GNN-GRU, no physics 35201
