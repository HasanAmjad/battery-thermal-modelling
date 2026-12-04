# Zero-shot test on real parallel-cell data (Onori group, Mendeley zh58byr53c)

Temperature RMSE [C] of each cell's rise above its start-of-step value; 4 cells per test.
No network weights were trained or changed. Settings: `stage1` = all constants as trained (hA 0.053 W/K); `rig_cooling` = hA 0.167 W/K from the rest-phase cooling time constant (466 s, step 6, not evaluated).

## discharge: mean RMSE [C]

| chemistry   |   ('rig_cooling', 'hybrid') |   ('rig_cooling', 'physics_only') |   ('stage1', 'hybrid') |   ('stage1', 'physics_only') |
|:------------|----------------------------:|----------------------------------:|-----------------------:|-----------------------------:|
| Mixed       |                        0.77 |                              1.03 |                   3.8  |                         3.12 |
| NCA         |                        0.72 |                              0.93 |                   3.72 |                         3.09 |
| NMC         |                        0.74 |                              0.95 |                   3.33 |                         2.72 |

All 54 tests: rig_cooling/hybrid 0.75, rig_cooling/physics_only 0.97, stage1/hybrid 3.62, stage1/physics_only 2.98

- stage1: hybrid better than physics-only in 0 of 54 tests (0 of 18 NMC).
- rig_cooling: hybrid better than physics-only in 54 of 54 tests (18 of 18 NMC).

### discharge, NMC (LG M50T) per condition, RMSE [C]

|                   |   ('rig_cooling', 'hybrid') |   ('rig_cooling', 'physics_only') |   ('stage1', 'hybrid') |   ('stage1', 'physics_only') |   ('measured', 'max rise C') |
|:------------------|----------------------------:|----------------------------------:|-----------------------:|-----------------------------:|-----------------------------:|
| ('Aged', 0, 10)   |                        0.83 |                              1.01 |                   3.03 |                         2.08 |                          6   |
| ('Aged', 0, 25)   |                        0.35 |                              0.45 |                   2.97 |                         2.61 |                          3.2 |
| ('Aged', 0, 40)   |                        0.41 |                              0.63 |                   4.35 |                         3.88 |                          4.4 |
| ('Aged', 1, 10)   |                        1.16 |                              1.47 |                   3.2  |                         2.17 |                          7.9 |
| ('Aged', 1, 25)   |                        0.75 |                              0.98 |                   2.69 |                         2.29 |                          5.7 |
| ('Aged', 1, 40)   |                        0.42 |                              0.62 |                   4.42 |                         3.95 |                          4.4 |
| ('Aged', 3, 10)   |                        1.54 |                              1.76 |                   2.37 |                         1.48 |                          8.3 |
| ('Aged', 3, 25)   |                        0.89 |                              1.1  |                   3.16 |                         2.56 |                          6.7 |
| ('Aged', 3, 40)   |                        0.5  |                              0.71 |                   3.2  |                         2.84 |                          5.6 |
| ('Unaged', 0, 10) |                        0.62 |                              0.89 |                   2.59 |                         1.95 |                          5.1 |
| ('Unaged', 0, 25) |                        0.59 |                              0.68 |                   3.37 |                         3    |                          3.4 |
| ('Unaged', 0, 40) |                        0.68 |                              0.79 |                   4.74 |                         4.24 |                          4.1 |
| ('Unaged', 1, 10) |                        1.39 |                              1.63 |                   2.51 |                         1.61 |                          7.3 |
| ('Unaged', 1, 25) |                        0.89 |                              1.11 |                   2.72 |                         2.26 |                          5.6 |
| ('Unaged', 1, 40) |                        0.54 |                              0.8  |                   3.74 |                         3.23 |                          6.2 |
| ('Unaged', 3, 10) |                        1.03 |                              1.35 |                   3.57 |                         2.49 |                          7.1 |
| ('Unaged', 3, 25) |                        0.42 |                              0.65 |                   4.27 |                         3.58 |                          5.2 |
| ('Unaged', 3, 40) |                        0.33 |                              0.52 |                   3.03 |                         2.74 |                          3.4 |

## charge: mean RMSE [C]

| chemistry   |   ('rig_cooling', 'hybrid') |   ('rig_cooling', 'physics_only') |   ('stage1', 'hybrid') |   ('stage1', 'physics_only') |
|:------------|----------------------------:|----------------------------------:|-----------------------:|-----------------------------:|
| Mixed       |                        0.55 |                              0.45 |                   0.78 |                         0.52 |
| NCA         |                        0.42 |                              0.32 |                   0.84 |                         0.69 |
| NMC         |                        0.54 |                              0.42 |                   0.81 |                         0.5  |

All 54 tests: rig_cooling/hybrid 0.50, rig_cooling/physics_only 0.40, stage1/hybrid 0.81, stage1/physics_only 0.57

- stage1: hybrid better than physics-only in 3 of 54 tests (0 of 18 NMC).
- rig_cooling: hybrid better than physics-only in 2 of 54 tests (0 of 18 NMC).

### charge, NMC (LG M50T) per condition, RMSE [C]

|                   |   ('rig_cooling', 'hybrid') |   ('rig_cooling', 'physics_only') |   ('stage1', 'hybrid') |   ('stage1', 'physics_only') |   ('measured', 'max rise C') |
|:------------------|----------------------------:|----------------------------------:|-----------------------:|-----------------------------:|-----------------------------:|
| ('Aged', 0, 10)   |                        0.58 |                              0.52 |                   0.52 |                         0.4  |                          1.7 |
| ('Aged', 0, 25)   |                        0.6  |                              0.45 |                   0.9  |                         0.53 |                          1.5 |
| ('Aged', 0, 40)   |                        0.54 |                              0.34 |                   1.05 |                         0.51 |                          1.1 |
| ('Aged', 1, 10)   |                        0.66 |                              0.57 |                   0.62 |                         0.27 |                          1.9 |
| ('Aged', 1, 25)   |                        0.72 |                              0.65 |                   0.67 |                         0.28 |                          2.3 |
| ('Aged', 1, 40)   |                        0.53 |                              0.4  |                   0.97 |                         0.48 |                          1.5 |
| ('Aged', 3, 10)   |                        0.6  |                              0.49 |                   0.71 |                         0.46 |                          2.1 |
| ('Aged', 3, 25)   |                        0.58 |                              0.41 |                   0.81 |                         0.49 |                          1.7 |
| ('Aged', 3, 40)   |                        0.78 |                              0.58 |                   1.19 |                         0.33 |                          1.6 |
| ('Unaged', 0, 10) |                        0.53 |                              0.44 |                   0.6  |                         0.42 |                          1.9 |
| ('Unaged', 0, 25) |                        0.37 |                              0.28 |                   0.99 |                         0.92 |                          1.2 |
| ('Unaged', 0, 40) |                        0.4  |                              0.25 |                   0.98 |                         0.64 |                          1.1 |
| ('Unaged', 1, 10) |                        0.36 |                              0.32 |                   0.61 |                         0.59 |                          1.2 |
| ('Unaged', 1, 25) |                        0.75 |                              0.68 |                   0.68 |                         0.28 |                          2   |
| ('Unaged', 1, 40) |                        0.49 |                              0.41 |                   0.89 |                         0.58 |                          1.4 |
| ('Unaged', 3, 10) |                        0.51 |                              0.41 |                   0.59 |                         0.38 |                          1.3 |
| ('Unaged', 3, 25) |                        0.34 |                              0.16 |                   0.89 |                         0.76 |                          0.9 |
| ('Unaged', 3, 40) |                        0.4  |                              0.29 |                   0.94 |                         0.68 |                          1.4 |
