# PM-09 results summary (auto-generated)

## Main table (RMSE in cycles; 95 % bootstrap CI over seeds)
|   fold | cond   | method        |   n |   rmse_mean |   rmse_sd |   ci_lo |   ci_hi |     ph |
|-------:|:-------|:--------------|----:|------------:|----------:|--------:|--------:|-------:|
|      1 | id     | cnn           |  10 |       9.466 |    1.301  |   8.76  |  10.3   | 0.5648 |
|      1 | id     | deephpm       |  10 |      10.76  |    2.177  |   9.442 |  12.02  | 0.4322 |
|      1 | id     | hybrid        |  10 |      11.33  |    2.088  |  10.06  |  12.51  | 0.3939 |
|      1 | id     | hybrid_oracle |  10 |      10.17  |    2.022  |   9.006 |  11.37  | 0.4632 |
|      1 | id     | lgbm          |  10 |       8.474 |    0.339  |   8.283 |   8.678 | 0.5233 |
|      1 | id     | lstm          |  10 |       9.594 |    1.638  |   8.679 |  10.6   | 0.554  |
|      1 | id     | pifeat        |  10 |       9.034 |    1.489  |   8.189 |   9.913 | 0.572  |
|      1 | id     | transformer   |  10 |       9.408 |    1.44   |   8.604 |  10.28  | 0.5405 |
|      1 | ood    | cnn           |  10 |      11.37  |    1.968  |  10.24  |  12.59  | 0.5098 |
|      1 | ood    | deephpm       |  10 |      13.31  |    1.768  |  12.28  |  14.33  | 0.3995 |
|      1 | ood    | hybrid        |  10 |      13.01  |    1.314  |  12.29  |  13.84  | 0.4144 |
|      1 | ood    | hybrid_oracle |  10 |      12.01  |    1.449  |  11.18  |  12.87  | 0.42   |
|      1 | ood    | hybrid_strict |  10 |      11.13  |    1.515  |  10.39  |  12.14  | 0.4539 |
|      1 | ood    | lgbm          |  10 |      12.49  |    0.7173 |  12.08  |  12.9   | 0.3856 |
|      1 | ood    | lstm          |  10 |      11.12  |    1.595  |  10.18  |  12.07  | 0.5239 |
|      1 | ood    | pifeat        |  10 |      11.65  |    1.381  |  10.92  |  12.56  | 0.4697 |
|      1 | ood    | transformer   |  10 |      11.38  |    2.507  |  10.01  |  12.95  | 0.48   |
|      2 | id     | cnn           |  10 |       9.975 |    1.194  |   9.393 |  10.75  | 0.3009 |
|      2 | id     | deephpm       |  10 |      10.02  |    1.214  |   9.374 |  10.79  | 0.3137 |
|      2 | id     | hybrid        |  10 |       9.261 |    0.7397 |   8.868 |   9.727 | 0.29   |
|      2 | id     | hybrid_oracle |  10 |       8.809 |    1.588  |   8.065 |   9.87  | 0.33   |
|      2 | id     | lgbm          |  10 |      10.26  |    0.5698 |   9.929 |  10.59  | 0.3394 |
|      2 | id     | lstm          |  10 |       9.548 |    0.4225 |   9.299 |   9.793 | 0.3579 |
|      2 | id     | pifeat        |  10 |       9.837 |    1.557  |   9.038 |  10.88  | 0.3096 |
|      2 | id     | transformer   |  10 |       9.428 |    0.4527 |   9.173 |   9.708 | 0.3109 |
|      2 | ood    | cnn           |  10 |      10.61  |    1.269  |   9.888 |  11.37  | 0.227  |
|      2 | ood    | deephpm       |  10 |       9.847 |    1.143  |   9.289 |  10.59  | 0.2845 |
|      2 | ood    | hybrid        |  10 |       9.702 |    0.79   |   9.255 |  10.18  | 0.2753 |
|      2 | ood    | hybrid_oracle |  10 |       8.939 |    0.5161 |   8.635 |   9.246 | 0.3443 |
|      2 | ood    | hybrid_strict |  10 |       9.169 |    0.5828 |   8.848 |   9.527 | 0.2708 |
|      2 | ood    | lgbm          |  10 |      10.35  |    0.8287 |   9.874 |  10.83  | 0.279  |
|      2 | ood    | lstm          |  10 |       9.296 |    0.4804 |   9.042 |   9.599 | 0.3446 |
|      2 | ood    | pifeat        |  10 |       9.759 |    1.552  |   8.958 |  10.78  | 0.2989 |
|      2 | ood    | transformer   |  10 |       9.172 |    0.3199 |   9.012 |   9.384 | 0.2857 |
|      3 | id     | cnn           |  10 |      11.29  |    1.769  |  10.32  |  12.37  | 0.2947 |
|      3 | id     | deephpm       |  10 |      11.08  |    2.074  |   9.982 |  12.41  | 0.3234 |
|      3 | id     | hybrid        |  10 |       9.099 |    1.954  |   8.193 |  10.4   | 0.3608 |
|      3 | id     | hybrid_oracle |  10 |       9.011 |    3.03   |   7.381 |  10.95  | 0.3616 |
|      3 | id     | lgbm          |  10 |      10.76  |    0.9187 |  10.21  |  11.28  | 0.3051 |
|      3 | id     | lstm          |  10 |       9.598 |    0.5405 |   9.278 |   9.908 | 0.4377 |
|      3 | id     | pifeat        |  10 |      10.19  |    2.156  |   9.058 |  11.58  | 0.3661 |
|      3 | id     | transformer   |  10 |      10.02  |    1.17   |   9.317 |  10.7   | 0.4    |
|      3 | ood    | cnn           |  10 |      11.19  |    1.185  |  10.62  |  11.96  | 0.2982 |
|      3 | ood    | deephpm       |  10 |      11.24  |    1.689  |  10.37  |  12.31  | 0.257  |
|      3 | ood    | hybrid        |  10 |      10.05  |    2.683  |   8.628 |  11.76  | 0.3202 |
|      3 | ood    | hybrid_oracle |  10 |       9.751 |    2.9    |   8.213 |  11.61  | 0.3441 |
|      3 | ood    | hybrid_strict |  10 |       9.534 |    2.237  |   8.403 |  11     | 0.3157 |
|      3 | ood    | lgbm          |  10 |      11.23  |    0.5576 |  10.9   |  11.55  | 0.2367 |
|      3 | ood    | lstm          |  10 |      10.31  |    0.496  |  10.04  |  10.62  | 0.4016 |
|      3 | ood    | pifeat        |  10 |      10.39  |    2.397  |   9.12  |  11.97  | 0.326  |
|      3 | ood    | transformer   |  10 |      10.33  |    0.6792 |   9.946 |  10.74  | 0.3515 |

## OOD gap G = ln(RMSE_OOD / RMSE_ID)
|   fold | method        |      mean |     std |   count |
|-------:|:--------------|----------:|--------:|--------:|
|      1 | cnn           |  0.1782   | 0.2496  |      10 |
|      1 | deephpm       |  0.2239   | 0.2119  |      10 |
|      1 | hybrid        |  0.1511   | 0.1979  |      10 |
|      1 | hybrid_oracle |  0.1771   | 0.1378  |      10 |
|      1 | lgbm          |  0.3872   | 0.07867 |      10 |
|      1 | lstm          |  0.1505   | 0.2334  |      10 |
|      1 | pifeat        |  0.2609   | 0.1807  |      10 |
|      1 | transformer   |  0.1797   | 0.241   |      10 |
|      2 | cnn           |  0.06142  | 0.1171  |      10 |
|      2 | deephpm       | -0.01661  | 0.08681 |      10 |
|      2 | hybrid        |  0.04627  | 0.09007 |      10 |
|      2 | hybrid_oracle |  0.02538  | 0.1606  |      10 |
|      2 | lgbm          |  0.007551 | 0.04764 |      10 |
|      2 | lstm          | -0.02703  | 0.03798 |      10 |
|      2 | pifeat        | -0.008111 | 0.04894 |      10 |
|      2 | transformer   | -0.02702  | 0.04224 |      10 |
|      3 | cnn           | -0.002671 | 0.1595  |      10 |
|      3 | deephpm       |  0.01962  | 0.1791  |      10 |
|      3 | hybrid        |  0.08875  | 0.1894  |      10 |
|      3 | hybrid_oracle |  0.08944  | 0.2004  |      10 |
|      3 | lgbm          |  0.04559  | 0.06948 |      10 |
|      3 | lstm          |  0.07195  | 0.06789 |      10 |
|      3 | pifeat        |  0.01666  | 0.09766 |      10 |
|      3 | transformer   |  0.03533  | 0.1286  |      10 |

## Strongest data-driven baseline B* per fold (validation RMSE, training classes only)
{np.int64(1): 'lstm', np.int64(2): 'lstm', np.int64(3): 'transformer'}

(sensitivity, chosen by test RMSE: {np.int64(1): 'lstm', np.int64(2): 'transformer', np.int64(3): 'lstm'})

Blocks left out of the hierarchical test (test units in one half only, DEVIATIONS D4): ['k1_other', 'k2_other']; 23 of 25 blocks used

## Pre-registered Bayesian tests (score: relative OOD RMSE for H1, difference in G for H2; >0 = PIML worse)
| contrast       | outcome     |   rope |   blocks |   seeds |   mean_score |   p_piml_better |   p_rope |   p_baseline_better | converged   | test                                                            | decision     |
|:---------------|:------------|-------:|---------:|--------:|-------------:|----------------:|---------:|--------------------:|:------------|:----------------------------------------------------------------|:-------------|
| hybrid vs B*   | H1 OOD RMSE |   0.05 |       23 |      10 |     0.1525   |        0.07246  |  0.1608  |             0.7668  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 39123, div 0.00 %) | inconclusive |
| hybrid vs B*   | H2 gap G    |   0.05 |       23 |      10 |     0.05031  |        0.008745 |  0.407   |             0.5842  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 50000, div 0.00 %) | inconclusive |
| pifeat vs B*   | H1 OOD RMSE |   0.05 |       23 |      10 |     0.08201  |        0.00092  |  0.6599  |             0.3392  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 44264, div 0.00 %) | inconclusive |
| pifeat vs B*   | H2 gap G    |   0.05 |       23 |      10 |     0.03554  |        0.002815 |  0.5823  |             0.4149  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 55841, div 0.00 %) | inconclusive |
| deephpm vs B*  | H1 OOD RMSE |   0.05 |       23 |      10 |     0.1564   |        0.0208   |  0.1671  |             0.8121  | True        | hierarchical (cmdstanpy A1; R-hat 1.001, ESS 7447, div 0.08 %)  | inconclusive |
| deephpm vs B*  | H2 gap G    |   0.05 |       23 |      10 |     0.02007  |        0.07154  |  0.8806  |             0.04782 | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 49962, div 0.00 %) | inconclusive |
| hybrid vs cnn  | H1 OOD RMSE |   0.05 |       23 |      10 |     0.08924  |        0.3987   |  0.09076 |             0.5105  | True        | hierarchical (cmdstanpy A1; R-hat 1.000, ESS 8840, div 0.02 %)  | inconclusive |
| hybrid vs cnn  | H2 gap G    |   0.05 |       23 |      10 |     0.01918  |        0.1011   |  0.4658  |             0.4331  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 52378, div 0.00 %) | inconclusive |
| pifeat vs cnn  | H1 OOD RMSE |   0.05 |       23 |      10 |     0.011    |        0.01968  |  0.8935  |             0.08681 | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 52727, div 0.00 %) | inconclusive |
| pifeat vs cnn  | H2 gap G    |   0.05 |       23 |      10 |     0.004414 |        0.1285   |  0.8382  |             0.03331 | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 52351, div 0.00 %) | inconclusive |
| deephpm vs cnn | H1 OOD RMSE |   0.05 |       23 |      10 |     0.06626  |        0.02386  |  0.7563  |             0.2198  | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 49542, div 0.00 %) | inconclusive |
| deephpm vs cnn | H2 gap G    |   0.05 |       23 |      10 |    -0.01105  |        0.04385  |  0.9101  |             0.04607 | True        | hierarchical (cmdstanpy A2; R-hat 1.000, ESS 40263, div 0.00 %) | inconclusive |

Sensitivity rows (ROPE 2 %, B* by test RMSE, exploratory X1/X2): `table_bayes.csv`; all sampler attempts and diagnostics (rule D3): `table_bayes_diag.csv`

## Friedman over 25 blocks: chi2 = 15.720, p = 0.0153
Mean ranks (1 = best):
| method      |   mean_rank |
|:------------|------------:|
| lstm        |        3.04 |
| transformer |        3.16 |
| hybrid      |        3.92 |
| lgbm        |        4.16 |
| pifeat      |        4.2  |
| cnn         |        4.56 |
| deephpm     |        4.96 |

## Per-fold Wilcoxon (OOD RMSE, P vs B*), Holm-corrected; Cliff's delta (< 0 = PIML lower RMSE)
|   fold | contrast               |   n |   median_diff |        p |   cliffs_delta |   d_lo |   d_hi |   p_holm |
|-------:|:-----------------------|----:|--------------:|---------:|---------------:|-------:|-------:|---------:|
|      1 | hybrid vs lstm         |  10 |     1.585     | 0.01953  |           0.68 |   0.24 |   0.96 |  0.1562  |
|      1 | pifeat vs lstm         |  10 |     0.3339    | 0.2754   |           0.2  |  -0.14 |   0.58 |  1       |
|      1 | deephpm vs lstm        |  10 |     1.109     | 0.009766 |           0.6  |   0.2  |   0.9  |  0.08789 |
|      2 | hybrid vs lstm         |  10 |     0.4437    | 0.2324   |           0.26 |  -0.36 |   0.82 |  1       |
|      2 | pifeat vs lstm         |  10 |     0.0006783 | 1        |           0.04 |  -0.4  |   0.56 |  1       |
|      2 | deephpm vs lstm        |  10 |     0.02521   | 0.375    |           0.3  |  -0.2  |   0.72 |  1       |
|      3 | hybrid vs transformer  |  10 |    -1.251     | 0.4316   |          -0.52 |  -1    |   0.04 |  1       |
|      3 | pifeat vs transformer  |  10 |    -0.8992    | 0.8457   |          -0.38 |  -0.8  |   0.18 |  1       |
|      3 | deephpm vs transformer |  10 |     0.5587    | 0.1055   |           0.4  |  -0.1  |   0.84 |  0.7383  |

## P1 calibration (surrogate hold-out R^2; theta-hat RMSE in normalised units; never used for selection)
| key       |     r2 |   theta_rmse_mean |   seconds |
|:----------|-------:|------------------:|----------:|
| env_k2_hA | 0.9998 |            0.5275 |     225.1 |
| env_k3_hB | 0.9998 |            0.4364 |     214.1 |
| env_k2_hB | 0.9998 |            0.3659 |     219.8 |
| env_k1_hA | 0.9999 |            0.3666 |     225.2 |
| strict_k1 | 0.9999 |            0.3432 |     225.4 |
| env_k1_hB | 0.9998 |            0.4662 |     231.5 |
| env_k3_hA | 0.9998 |            0.3312 |     217.7 |
| strict_k2 | 0.9998 |            0.4414 |     219.8 |
| strict_k3 | 0.9999 |            0.42   |     210.4 |

## Failed jobs: 0


## Compute
Total train seconds (runs): 129049; tuning seconds: 114044