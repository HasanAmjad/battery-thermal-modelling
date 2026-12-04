# Hidden physics: R(T) and random contact resistance. Results tables

Temperature RMSE [C] on unseen grid_5x5, grid_4x6, round_5x5 (30 s grid), mean over trajectories then mean ± std over 3 seeds.

## In range (1C 25 C charge/discharge, 0.5C 30 C discharge)

|                                           | R(T) hidden   | random contacts hidden   | both hidden   |
|:------------------------------------------|:--------------|:-------------------------|:--------------|
| Physics only                              | 1.365         | 1.384                    | 1.415         |
| Hybrid, no neighbours (+ neighbour count) | 1.022 ± 0.271 | 0.307 ± 0.032            | 0.746 ± 0.130 |
| Hybrid, graph mean + neighbour count      | 0.955 ± 0.208 | 0.285 ± 0.035            | 0.639 ± 0.019 |
| GRU, no physics                           | 0.354 ± 0.097 | 0.491 ± 0.060            | 0.369 ± 0.060 |

## 1C discharge at 40 C ambient (outside the trained 15-35 C)

|                                           | R(T) hidden   | random contacts hidden   | both hidden   |
|:------------------------------------------|:--------------|:-------------------------|:--------------|
| Physics only                              | 3.752         | 1.290                    | 3.814         |
| Hybrid, no neighbours (+ neighbour count) | 0.209 ± 0.118 | 0.368 ± 0.029            | 0.243 ± 0.038 |
| Hybrid, graph mean + neighbour count      | 0.202 ± 0.066 | 0.372 ± 0.079            | 0.298 ± 0.027 |
| GRU, no physics                           | 0.469 ± 0.060 | 0.766 ± 0.019            | 0.506 ± 0.114 |

## Learned heat vs hidden heat

|                                                                                                            | heat_corr   | gain_rev    | gain_R       | gain_contact   |
|:-----------------------------------------------------------------------------------------------------------|:------------|:------------|:-------------|:---------------|
| ('R(T) hidden', '40 C ambient (outside training)', 'Hybrid, graph mean + neighbour count')                 | 0.96 ± 0.02 | 0.65 ± 0.09 | -0.27 ± 0.64 | –              |
| ('R(T) hidden', '40 C ambient (outside training)', 'Hybrid, no neighbours (+ neighbour count)')            | 0.97 ± 0.00 | 0.70 ± 0.04 | -0.05 ± 0.08 | –              |
| ('R(T) hidden', 'in range', 'Hybrid, graph mean + neighbour count')                                        | 0.96 ± 0.01 | 0.66 ± 0.02 | -0.67 ± 0.39 | –              |
| ('R(T) hidden', 'in range', 'Hybrid, no neighbours (+ neighbour count)')                                   | 0.97 ± 0.00 | 0.70 ± 0.06 | -0.53 ± 0.57 | –              |
| ('both hidden', '40 C ambient (outside training)', 'Hybrid, graph mean + neighbour count')                 | 0.96 ± 0.00 | 0.69 ± 0.03 | 0.19 ± 0.53  | 0.52 ± 0.07    |
| ('both hidden', '40 C ambient (outside training)', 'Hybrid, no neighbours (+ neighbour count)')            | 0.95 ± 0.01 | 0.65 ± 0.01 | -0.04 ± 0.18 | 0.41 ± 0.11    |
| ('both hidden', 'in range', 'Hybrid, graph mean + neighbour count')                                        | 0.95 ± 0.00 | 0.69 ± 0.01 | -1.22 ± 0.39 | 0.47 ± 0.04    |
| ('both hidden', 'in range', 'Hybrid, no neighbours (+ neighbour count)')                                   | 0.95 ± 0.00 | 0.67 ± 0.04 | -1.11 ± 1.01 | 0.39 ± 0.03    |
| ('random contacts hidden', '40 C ambient (outside training)', 'Hybrid, graph mean + neighbour count')      | 0.95 ± 0.01 | 0.75 ± 0.01 | –            | 0.48 ± 0.03    |
| ('random contacts hidden', '40 C ambient (outside training)', 'Hybrid, no neighbours (+ neighbour count)') | 0.94 ± 0.00 | 0.75 ± 0.05 | –            | 0.35 ± 0.03    |
| ('random contacts hidden', 'in range', 'Hybrid, graph mean + neighbour count')                             | 0.96 ± 0.00 | 0.80 ± 0.01 | –            | 0.37 ± 0.02    |
| ('random contacts hidden', 'in range', 'Hybrid, no neighbours (+ neighbour count)')                        | 0.96 ± 0.00 | 0.79 ± 0.03 | –            | 0.26 ± 0.03    |
