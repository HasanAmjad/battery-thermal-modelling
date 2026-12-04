# Initial results (stage 1: reversible heat hidden)

Splits: val = training layouts at unseen ambient temperatures; test_layout = unseen layouts (row of 8, 2x4, 3x4) at training-like conditions; test_full = unseen layouts at 2C and a drive cycle, at 5 and 45 C.

## Temperature RMSE [C], all cells, mean over trajectories

| split       |   physics_only |   hybrid |   hybrid_lam0 |   hybrid_learn_physics |   graph_node_nophysics |   mlp_nograph |
|:------------|---------------:|---------:|--------------:|-----------------------:|-----------------------:|--------------:|
| val         |          1.44  |    0.172 |         0.177 |                  0.269 |                  0.404 |         4.048 |
| test_layout |          1.511 |    0.173 |         0.178 |                  0.23  |                  0.448 |         4.706 |
| test_full   |          1.617 |    1.562 |         1.5   |                  2.671 |                 14.175 |        15.523 |

## Temperature RMSE [C] by unseen layout

|                             |   physics_only |   hybrid |   hybrid_lam0 |   hybrid_learn_physics |   graph_node_nophysics |   mlp_nograph |
|:----------------------------|---------------:|---------:|--------------:|-----------------------:|-----------------------:|--------------:|
| ('test_full', 'grid_2x4')   |          1.623 |    1.59  |         1.526 |                  2.696 |                 14.322 |        15.67  |
| ('test_full', 'grid_3x4')   |          1.637 |    1.683 |         1.615 |                  2.761 |                 14.737 |        16.088 |
| ('test_full', 'row_8')      |          1.59  |    1.413 |         1.359 |                  2.557 |                 13.467 |        14.81  |
| ('test_layout', 'grid_2x4') |          1.52  |    0.16  |         0.169 |                  0.222 |                  0.399 |         4.775 |
| ('test_layout', 'grid_3x4') |          1.544 |    0.188 |         0.202 |                  0.227 |                  0.55  |         4.973 |
| ('test_layout', 'row_8')    |          1.47  |    0.17  |         0.161 |                  0.239 |                  0.394 |         4.37  |

## Temperature RMSE [C] by test_full condition

| condition        |   physics_only |   hybrid |   hybrid_lam0 |   hybrid_learn_physics |   graph_node_nophysics |   mlp_nograph |
|:-----------------|---------------:|---------:|--------------:|-----------------------:|-----------------------:|--------------:|
| discharge_2C_45C |          2.631 |    0.785 |         0.771 |                  3.423 |                 19.57  |        21.392 |
| discharge_2C_5C  |          1.567 |    1.14  |         1.097 |                  3.043 |                 11.068 |        11.566 |
| drive_45C        |          0.489 |    1.993 |         1.807 |                  1.717 |                 13.085 |        14.455 |
| drive_5C         |          1.78  |    2.329 |         2.326 |                  2.502 |                 12.978 |        14.677 |

## Learned heat vs true missing heat: RMSE [W]

(physics only: this is the size of the missing heat; no-physics models: not comparable)

| split       |   physics_only |   hybrid |   hybrid_lam0 |   hybrid_learn_physics |   graph_node_nophysics |   mlp_nograph |
|:------------|---------------:|---------:|--------------:|-----------------------:|-----------------------:|--------------:|
| val         |          0.191 |    0.044 |         0.044 |                  0.077 |                    nan |           nan |
| test_layout |          0.213 |    0.058 |         0.058 |                  0.106 |                    nan |           nan |
| test_full   |          0.437 |    0.337 |         0.332 |                  0.367 |                    nan |           nan |

## Learned heat vs true missing heat: correlation

| split       |   physics_only |   hybrid |   hybrid_lam0 |   hybrid_learn_physics |   graph_node_nophysics |   mlp_nograph |
|:------------|---------------:|---------:|--------------:|-----------------------:|-----------------------:|--------------:|
| val         |            nan |    0.963 |         0.964 |                  0.954 |                    nan |           nan |
| test_layout |            nan |    0.947 |         0.949 |                  0.947 |                    nan |           nan |
| test_full   |            nan |    0.692 |         0.699 |                  0.658 |                    nan |           nan |

## Physics parameters after training (runs that learn them)

- known values: R = 21.78 mOhm, hA = 0.0531 W/K, k = 0.0500 W/K
- hybrid_learn_physics: R = 16.88 mOhm, hA = 0.0433 W/K, k = 0.0454 W/K
