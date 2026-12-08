**Table S2. Recourse metrics by processor**

| Dataset       | Setting        | Model    | Processor                |   Validity |   Actionability |   Proximity |   Sparsity | Diversity   | Δcost   |   Valid CFs |
|:--------------|:---------------|:---------|:-------------------------|-----------:|----------------:|------------:|-----------:|:------------|:--------|------------:|
| HELOC         | unaware        | LR       | baseline                 |       1    |           0.792 |       0.392 |      4.54  | 0.332       | –       |         100 |
| HELOC         | unaware        | XGBoost  | baseline                 |       0.7  |           1     |       0.034 |      0.671 | 0.028       | –       |          70 |
| HELOC         | unaware        | LightGBM | baseline                 |       0.92 |           0.837 |       0.036 |      0.717 | 0.022       | –       |          92 |
| HELOC         | unaware        | MLP      | baseline                 |       0.88 |           0.874 |       0.337 |      3.852 | 0.645       | –       |          88 |
| HELOC         | with-protected | LR       | baseline                 |       1    |           1     |       0.282 |      3.72  | 0.232       | –       |         100 |
| HELOC         | with-protected | XGBoost  | baseline                 |       0.69 |           1     |       0.023 |      0.464 | 0.017       | –       |          69 |
| HELOC         | with-protected | LightGBM | baseline                 |       0.93 |           0.858 |       0.032 |      0.634 | 0.01        | –       |          93 |
| HELOC         | with-protected | MLP      | baseline                 |       0.85 |           1     |       0.296 |      3.929 | 0.481       | –       |          85 |
| German Credit | unaware        | LR       | baseline                 |       0.74 |           1     |       0.047 |      1.176 | 0.229       | 0.06    |          74 |
| German Credit | unaware        | LR       | reweighing               |       0.74 |           1     |       0.113 |      2.068 | –           | 0.024   |          74 |
| German Credit | unaware        | LR       | disparate_impact_remover |       0.65 |           1     |       0.048 |      1.2   | –           | 0.066   |          65 |
| German Credit | unaware        | XGBoost  | baseline                 |       0.99 |           1     |       0.028 |      0.556 | 0.02        | 0.046   |          99 |
| German Credit | unaware        | XGBoost  | reweighing               |       0.93 |           1     |       0.019 |      0.387 | –           | 0.001   |          93 |
| German Credit | unaware        | XGBoost  | disparate_impact_remover |       0.89 |           1     |       0.025 |      0.494 | –           | 0.02    |          89 |
| German Credit | unaware        | LightGBM | baseline                 |       0.86 |           1     |       0.019 |      0.372 | 0.015       | 0.005   |          86 |
| German Credit | unaware        | LightGBM | reweighing               |       0.95 |           1     |       0.016 |      0.316 | –           | 0.007   |          95 |
| German Credit | unaware        | LightGBM | disparate_impact_remover |       0.89 |           1     |       0.017 |      0.337 | –           | 0.016   |          89 |
| German Credit | unaware        | MLP      | baseline                 |       0.65 |           1     |       0.034 |      0.738 | 0.268       | 0.009   |          65 |
| German Credit | unaware        | MLP      | reweighing               |       0.54 |           1     |       0.03  |      0.944 | –           | 0.103   |          54 |
| German Credit | unaware        | MLP      | disparate_impact_remover |       0.78 |           1     |       0.016 |      0.808 | –           | 0.002   |          78 |
| German Credit | with-protected | LR       | baseline                 |       0.71 |           0.911 |       0.054 |      1.352 | 0.245       | 0.058   |          71 |
| German Credit | with-protected | LR       | reweighing               |       0.83 |           0.915 |       0.104 |      2.084 | –           | 0.077   |          83 |
| German Credit | with-protected | LR       | disparate_impact_remover |       0.73 |           1     |       0.027 |      0.699 | –           | 0.017   |          73 |
| German Credit | with-protected | XGBoost  | baseline                 |       0.92 |           0.889 |       0.022 |      0.435 | 0.016       | 0.033   |          92 |
| German Credit | with-protected | XGBoost  | reweighing               |       0.95 |           0.932 |       0.02  |      0.4   | –           | 0.014   |          95 |
| German Credit | with-protected | XGBoost  | disparate_impact_remover |       0.87 |           1     |       0.029 |      0.586 | –           | 0.026   |          87 |
| German Credit | with-protected | LightGBM | baseline                 |       0.88 |           0.913 |       0.015 |      0.296 | 0.006       | 0.034   |          88 |
| German Credit | with-protected | LightGBM | reweighing               |       0.9  |           0.917 |       0.016 |      0.322 | –           | 0.017   |          90 |
| German Credit | with-protected | LightGBM | disparate_impact_remover |       0.91 |           1     |       0.02  |      0.396 | –           | 0.015   |          91 |
| German Credit | with-protected | MLP      | baseline                 |       0.72 |           0.907 |       0.068 |      1.528 | 0.194       | 0.104   |          72 |
| German Credit | with-protected | MLP      | reweighing               |       0.65 |           0.929 |       0.042 |      0.908 | –           | 0.114   |          65 |
| German Credit | with-protected | MLP      | disparate_impact_remover |       0.78 |           1     |       0.006 |      0.41  | –           | 0.007   |          78 |
| Lending Club  | unaware        | LR       | baseline                 |       1    |           1     |       0.355 |      2     | 0.984       | 0.086   |         100 |
| Lending Club  | unaware        | LR       | reweighing               |       1    |           1     |       0.28  |      1.4   | –           | 0.131   |         100 |
| Lending Club  | unaware        | XGBoost  | baseline                 |       1    |           1     |       0.024 |      0.48  | 0.017       | 0.003   |         100 |
| Lending Club  | unaware        | XGBoost  | reweighing               |       1    |           1     |       0.026 |      0.51  | –           | 0.01    |         100 |
| Lending Club  | unaware        | LightGBM | baseline                 |       0.99 |           1     |       0.034 |      0.687 | 0.023       | 0.01    |          99 |
| Lending Club  | unaware        | LightGBM | reweighing               |       1    |           1     |       0.029 |      0.58  | –           | 0.009   |         100 |
| Lending Club  | unaware        | MLP      | baseline                 |       1    |           1     |       0.317 |      1.48  | 1.018       | 0.09    |         100 |
| Lending Club  | unaware        | MLP      | reweighing               |       1    |           1     |       0.246 |      1.55  | –           | 0.072   |         100 |
| Lending Club  | with-protected | LR       | baseline                 |       1    |           1     |       0.238 |      1.32  | 0.735       | 0.012   |         100 |
| Lending Club  | with-protected | LR       | reweighing               |       1    |           1     |       0.275 |      1.4   | –           | 0.021   |         100 |
| Lending Club  | with-protected | XGBoost  | baseline                 |       1    |           1     |       0.033 |      0.66  | 0.021       | 0.003   |         100 |
| Lending Club  | with-protected | XGBoost  | reweighing               |       1    |           1     |       0.02  |      0.39  | –           | 0.002   |         100 |
| Lending Club  | with-protected | LightGBM | baseline                 |       0.96 |           1     |       0.029 |      0.583 | 0.012       | 0.006   |          96 |
| Lending Club  | with-protected | LightGBM | reweighing               |       0.99 |           0.875 |       0.025 |      0.505 | –           | 0.004   |          99 |
| Lending Club  | with-protected | MLP      | baseline                 |       1    |           1     |       0.351 |      1.76  | 0.53        | 0.119   |         100 |
| Lending Club  | with-protected | MLP      | reweighing               |       1    |           1     |       0.335 |      1.87  | –           | 0.218   |         100 |
