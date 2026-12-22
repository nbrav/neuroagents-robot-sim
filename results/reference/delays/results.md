# Tool-path tracking across feedback delays

Mean Y–Z trajectory RMSE in millimetres, with ±1 sample standard deviation across five training seeds. Lower is better. The PD run is deterministic. Bold marks the lowest observed mean at a given delay.

| Delay (ms) | PD | RNN-0 | RNN-60 | RNN-100 | RNN-Random | RNN-Matched |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 62.8 | **51.3 ± 5.0** | 54.2 ± 8.6 | 54.6 ± 2.8 | 62.7 ± 11.8 | **51.3 ± 5.0** |
| 20 | 60.1 | 55.1 ± 7.2 | 56.0 ± 14.0 | **52.9 ± 3.1** | 61.4 ± 12.8 | 59.7 ± 17.7 |
| 40 | 57.4 | 62.1 ± 10.9 | 59.0 ± 19.9 | 51.9 ± 3.7 | 60.2 ± 13.9 | **50.9 ± 8.0** |
| 60 | 54.6 | 74.2 ± 11.2 | 63.3 ± 24.5 | **53.3 ± 5.9** | 60.8 ± 13.7 | 63.3 ± 24.5 |
| 70 | 53.3 | 81.2 ± 15.2 | 68.6 ± 25.9 | 53.5 ± 6.0 | 62.2 ± 12.6 | **49.1 ± 3.2** |
| 75 | 105.6 | 85.8 ± 17.1 | 68.7 ± 25.5 | **54.8 ± 7.0** | 62.8 ± 12.3 | 61.7 ± 20.9 |
| 80 | 128.1 | 90.7 ± 18.3 | 70.0 ± 23.6 | 55.7 ± 7.5 | 63.2 ± 12.4 | **50.5 ± 2.7** |
| 100 | 165.4 | 112.8 ± 21.2 | 81.2 ± 20.7 | **61.5 ± 10.5** | 65.7 ± 12.3 | **61.5 ± 10.5** |
| 125 | 194.8 | 140.4 ± 21.5 | 102.4 ± 12.5 | 79.0 ± 17.1 | 68.7 ± 12.6 | **60.8 ± 18.2** |
| 150 | 211.9 | 163.2 ± 20.1 | 124.4 ± 8.3 | 90.6 ± 12.6 | 72.5 ± 9.3 | **59.5 ± 5.8** |
| 175 | 216.2 | 181.7 ± 16.9 | 146.7 ± 9.2 | 106.0 ± 14.6 | 84.6 ± 8.4 | **74.3 ± 18.8** |
| 200 | 236.8 | 195.6 ± 15.4 | 159.7 ± 8.6 | 132.5 ± 13.8 | 104.4 ± 8.8 | **60.3 ± 4.9** |

## Across the 12 tested delays

Each delay has equal weight. For each RNN strategy, the 12 RMSE values were averaged within each seed, then summarized across seeds. The tested delays are unevenly spaced.

| Controller | Mean path RMSE (mm) | Runs with contact |
|---|---:|---:|
| PD | 128.9 | 7 / 12 |
| RNN-0 | 107.8 ± 12.1 | 19 / 60 |
| RNN-60 | 87.9 ± 12.7 | 12 / 60 |
| RNN-100 | 70.5 ± 7.5 | 4 / 60 |
| RNN-Random | 69.1 ± 9.8 | 0 / 60 |
| RNN-Matched | 58.6 ± 5.6 | 0 / 60 |

Matched uses a different network for each test delay. Its 0, 60 and 100 ms cells share the same runs as the corresponding fixed-delay controllers. Random was trained at delays sampled from 0–150 ms. Its 175 and 200 ms tests are outside that range.

A contact means at least one simulated contact during a run. Error bars describe training variation under fixed simulation conditions. The comparison does not establish a hardware stability limit or statistical significance.
