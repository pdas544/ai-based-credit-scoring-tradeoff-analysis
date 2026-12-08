**Table 4. Counterfactual recourse metrics (baseline models)**

| Dataset       | Setting        | Model    |   Validity |   Actionability |   Proximity |   Sparsity |   Diversity | Δcost   |
|:--------------|:---------------|:---------|-----------:|----------------:|------------:|-----------:|------------:|:--------|
| HELOC         | unaware        | LR       |       1    |           0.792 |       0.392 |      4.54  |       0.332 | –       |
| HELOC         | unaware        | XGBoost  |       0.7  |           1     |       0.034 |      0.671 |       0.028 | –       |
| HELOC         | unaware        | LightGBM |       0.92 |           0.837 |       0.036 |      0.717 |       0.022 | –       |
| HELOC         | unaware        | MLP      |       0.88 |           0.874 |       0.337 |      3.852 |       0.645 | –       |
| HELOC         | with-protected | LR       |       1    |           1     |       0.282 |      3.72  |       0.232 | –       |
| HELOC         | with-protected | XGBoost  |       0.69 |           1     |       0.023 |      0.464 |       0.017 | –       |
| HELOC         | with-protected | LightGBM |       0.93 |           0.858 |       0.032 |      0.634 |       0.01  | –       |
| HELOC         | with-protected | MLP      |       0.85 |           1     |       0.296 |      3.929 |       0.481 | –       |
| German Credit | unaware        | LR       |       0.74 |           1     |       0.047 |      1.176 |       0.229 | 0.06    |
| German Credit | unaware        | XGBoost  |       0.99 |           1     |       0.028 |      0.556 |       0.02  | 0.046   |
| German Credit | unaware        | LightGBM |       0.86 |           1     |       0.019 |      0.372 |       0.015 | 0.005   |
| German Credit | unaware        | MLP      |       0.65 |           1     |       0.034 |      0.738 |       0.268 | 0.009   |
| German Credit | with-protected | LR       |       0.71 |           0.911 |       0.054 |      1.352 |       0.245 | 0.058   |
| German Credit | with-protected | XGBoost  |       0.92 |           0.889 |       0.022 |      0.435 |       0.016 | 0.033   |
| German Credit | with-protected | LightGBM |       0.88 |           0.913 |       0.015 |      0.296 |       0.006 | 0.034   |
| German Credit | with-protected | MLP      |       0.72 |           0.907 |       0.068 |      1.528 |       0.194 | 0.104   |
| Lending Club  | unaware        | LR       |       1    |           1     |       0.355 |      2     |       0.984 | 0.086   |
| Lending Club  | unaware        | XGBoost  |       1    |           1     |       0.024 |      0.48  |       0.017 | 0.003   |
| Lending Club  | unaware        | LightGBM |       0.99 |           1     |       0.034 |      0.687 |       0.023 | 0.01    |
| Lending Club  | unaware        | MLP      |       1    |           1     |       0.317 |      1.48  |       1.018 | 0.09    |
| Lending Club  | with-protected | LR       |       1    |           1     |       0.238 |      1.32  |       0.735 | 0.012   |
| Lending Club  | with-protected | XGBoost  |       1    |           1     |       0.033 |      0.66  |       0.021 | 0.003   |
| Lending Club  | with-protected | LightGBM |       0.96 |           1     |       0.029 |      0.583 |       0.012 | 0.006   |
| Lending Club  | with-protected | MLP      |       1    |           1     |       0.351 |      1.76  |       0.53  | 0.119   |

*Note.* Counterfactuals generated for up to 100 rejected applicants per configuration (diversity: K=3 counterfactuals for up to 20); HELOC has no protected group, so Δcost is not defined; Δcost = gap in mean recourse cost between protected and non-protected groups.
