**Table 6. Non-dominated configurations (per dataset)**

| Dataset       | Setting        | Model    | Processor                |   Accuracy |   ΔEOD |   Proximity |   ECE | Front              |
|:--------------|:---------------|:---------|:-------------------------|-----------:|-------:|------------:|------:|:-------------------|
| German Credit | with-protected | LightGBM | baseline                 |      0.755 |  0.031 |       0.015 | 0.109 | 3 and 4 objectives |
| German Credit | with-protected | XGBoost  | baseline                 |      0.752 |  0.028 |       0.022 | 0.093 | 3 and 4 objectives |
| German Credit | unaware        | LightGBM | reweighing               |      0.749 |  0.018 |       0.016 | 0.112 | 3 and 4 objectives |
| German Credit | with-protected | MLP      | disparate impact remover |      0.697 |  0.082 |       0.006 | 0.174 | 3 and 4 objectives |
| German Credit | unaware        | LightGBM | baseline                 |      0.754 |  0.034 |       0.019 | 0.102 | 4 objectives only  |
| German Credit | unaware        | XGBoost  | baseline                 |      0.741 |  0.048 |       0.028 | 0.091 | 4 objectives only  |
| German Credit | with-protected | XGBoost  | reweighing               |      0.738 |  0.043 |       0.02  | 0.09  | 4 objectives only  |
| German Credit | unaware        | XGBoost  | reweighing               |      0.727 |  0.036 |       0.019 | 0.096 | 4 objectives only  |
| Lending Club  | with-protected | LightGBM | reweighing               |      0.679 |  0.013 |       0.025 | 0.244 | 3 and 4 objectives |
| Lending Club  | with-protected | XGBoost  | reweighing               |      0.67  |  0.014 |       0.02  | 0.258 | 3 and 4 objectives |
| Lending Club  | unaware        | LightGBM | reweighing               |      0.666 |  0.013 |       0.029 | 0.249 | 3 and 4 objectives |
| Lending Club  | unaware        | XGBoost  | reweighing               |      0.661 |  0.012 |       0.026 | 0.263 | 3 and 4 objectives |
| Lending Club  | unaware        | LR       | baseline                 |      0.644 |  0.01  |       0.355 | 0.272 | 3 and 4 objectives |
| Lending Club  | unaware        | LR       | reweighing               |      0.644 |  0.011 |       0.28  | 0.271 | 3 and 4 objectives |
| Lending Club  | unaware        | LightGBM | baseline                 |      0.657 |  0.013 |       0.034 | 0.258 | 4 objectives only  |

*Note.* Objectives: accuracy (maximise), ΔEOD, recourse proximity and, for the four-objective set, ECE (minimise). Fronts are computed within each dataset over the configurations that have recourse results (baseline, reweighing and disparate impact remover; HELOC is excluded because it has no protected attribute). Proximity is not strictly comparable across model classes because the counterfactual search differs.
