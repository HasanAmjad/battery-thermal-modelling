# Zero-shot test on the UPV semi-solid 3s1p module (Zenodo 17802637)

Temperature RMSE [C] over the 3 cells (each cell = mean of its thermocouples), whole scored window.
rig_matched: 35 Ah cell = 7 x LG M50; hA no plate 0.09 W/K (tau 5731 s), plate 0.30 W/K (tau 1783 s), from unscored rests.

|                                  |   ('rig_matched', 'hybrid') |   ('rig_matched', 'physics_only') |   ('stage1', 'hybrid') |   ('stage1', 'physics_only') |   ('measured', 'range C') |
|:---------------------------------|----------------------------:|----------------------------------:|-----------------------:|-----------------------------:|--------------------------:|
| ('Bus cycle', 'no plate')        |                        0.39 |                              0.55 |                  48.81 |                        47.2  |                       0.9 |
| ('Bus cycle', 'plate 0.5 l/min') |                        0.25 |                              0.48 |                  54.05 |                        49.68 |                       1.3 |
| ('Bus cycle', 'plate 1 l/min')   |                        0.34 |                              0.46 |                  48.1  |                        46.48 |                       1.3 |
| ('CC 0.33C', 'no plate')         |                        1.27 |                              1    |                  66.86 |                        52.24 |                       7.4 |
| ('CC 0.33C', 'plate 0.5 l/min')  |                        1.15 |                              1.05 |                  66.08 |                        51.97 |                       3.4 |
| ('CC 1C', 'no plate')            |                       60.88 |                             11.9  |                 368.34 |                       351.25 |                      18.7 |
| ('CC 1C', 'plate 1 l/min')       |                        7.66 |                              4.09 |                 336.91 |                       322.37 |                       9.5 |
| ('CC 1C', 'plate 2 l/min')       |                        5.57 |                              4.47 |                 343.92 |                       328.03 |                       9.3 |
| ('EV cycle', 'no plate')         |                        0.18 |                              0.43 |                  36.08 |                        35.07 |                       1.2 |
| ('EV cycle', 'plate 0.5 l/min')  |                        0.25 |                              0.48 |                  43.3  |                        41.15 |                       1.8 |
| ('EV cycle', 'plate 1 l/min')    |                        0.21 |                              0.37 |                  34.99 |                        34.03 |                       1.5 |

- stage1: hybrid better than physics-only in 0 of 11 tests; mean RMSE hybrid 131.59, physics 123.59.
- rig_matched: hybrid better than physics-only in 6 of 11 tests; mean RMSE hybrid 7.10, physics 2.30.
