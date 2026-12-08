**Table S1. Model performance, calibration and fairness, all settings**

| Dataset       | Setting        | Model    |   ROC-AUC |   Gini |   ECE |   ECE (Platt) |   ECE (isotonic) | ΔEOD   |   ECL per applicant |   ECL / observed loss |   Profit per applicant |
|:--------------|:---------------|:---------|----------:|-------:|------:|--------------:|-----------------:|:-------|--------------------:|----------------------:|-----------------------:|
| HELOC         | unaware        | LR       |     0.796 |  0.592 | 0.019 |         0.021 |            0.026 | –      |               0.228 |                  0.97 |                  0.014 |
| HELOC         | unaware        | XGBoost  |     0.795 |  0.591 | 0.03  |         0.023 |            0.033 | –      |               0.228 |                  0.97 |                  0.011 |
| HELOC         | unaware        | LightGBM |     0.786 |  0.573 | 0.033 |         0.024 |            0.039 | –      |               0.23  |                  0.98 |                  0.009 |
| HELOC         | unaware        | MLP      |     0.788 |  0.576 | 0.027 |         0.025 |            0.044 | –      |               0.233 |                  0.99 |                  0.01  |
| HELOC         | with-protected | LR       |     0.796 |  0.592 | 0.019 |         0.021 |            0.026 | –      |               0.228 |                  0.97 |                  0.014 |
| HELOC         | with-protected | XGBoost  |     0.795 |  0.591 | 0.03  |         0.023 |            0.033 | –      |               0.228 |                  0.97 |                  0.011 |
| HELOC         | with-protected | LightGBM |     0.786 |  0.573 | 0.033 |         0.024 |            0.039 | –      |               0.23  |                  0.98 |                  0.009 |
| HELOC         | with-protected | MLP      |     0.788 |  0.576 | 0.027 |         0.025 |            0.044 | –      |               0.233 |                  0.99 |                  0.01  |
| German Credit | unaware        | LR       |     0.783 |  0.566 | 0.166 |         0.031 |            0.089 | 0.031  |               0.449 |                  1.5  |                  0.062 |
| German Credit | unaware        | XGBoost  |     0.785 |  0.571 | 0.139 |         0.046 |            0.086 | 0.048  |               0.38  |                  1.26 |                  0.079 |
| German Credit | unaware        | LightGBM |     0.777 |  0.554 | 0.162 |         0.041 |            0.081 | 0.034  |               0.32  |                  1.07 |                  0.088 |
| German Credit | unaware        | MLP      |     0.743 |  0.486 | 0.147 |         0.044 |            0.079 | 0.066  |               0.479 |                  1.6  |                  0.037 |
| German Credit | with-protected | LR       |     0.782 |  0.565 | 0.166 |         0.037 |            0.079 | 0.029  |               0.449 |                  1.5  |                  0.06  |
| German Credit | with-protected | XGBoost  |     0.779 |  0.557 | 0.124 |         0.054 |            0.072 | 0.028  |               0.373 |                  1.25 |                  0.079 |
| German Credit | with-protected | LightGBM |     0.777 |  0.554 | 0.167 |         0.074 |            0.099 | 0.031  |               0.316 |                  1.05 |                  0.089 |
| German Credit | with-protected | MLP      |     0.767 |  0.535 | 0.153 |         0.065 |            0.075 | 0.058  |               0.455 |                  1.52 |                  0.053 |
| Lending Club  | unaware        | LR       |     0.686 |  0.372 | 0.274 |         0.004 |            0.004 | 0.010  |               0.398 |                  2.39 |                  0.044 |
| Lending Club  | unaware        | XGBoost  |     0.694 |  0.387 | 0.267 |         0.005 |            0.007 | 0.014  |               0.393 |                  2.36 |                  0.051 |
| Lending Club  | unaware        | LightGBM |     0.696 |  0.392 | 0.256 |         0.006 |            0.006 | 0.013  |               0.386 |                  2.31 |                  0.051 |
| Lending Club  | unaware        | MLP      |     0.681 |  0.361 | 0.319 |         0.007 |            0.004 | 0.018  |               0.391 |                  2.34 |                  0.045 |
| Lending Club  | with-protected | LR       |     0.688 |  0.377 | 0.274 |         0.004 |            0.003 | 0.013  |               0.397 |                  2.38 |                  0.045 |
| Lending Club  | with-protected | XGBoost  |     0.706 |  0.412 | 0.263 |         0.005 |            0.004 | 0.017  |               0.39  |                  2.34 |                  0.057 |
| Lending Club  | with-protected | LightGBM |     0.709 |  0.418 | 0.252 |         0.005 |            0.008 | 0.014  |               0.382 |                  2.29 |                  0.058 |
| Lending Club  | with-protected | MLP      |     0.685 |  0.37  | 0.287 |         0.005 |            0.003 | 0.017  |               0.392 |                  2.35 |                  0.04  |

*Note.* Out-of-fold results from 5-fold stratified cross-validation. ΔEOD is the equalized-odds gap of the baseline model (mean over protected attributes); HELOC has no protected attribute. 'unaware' excludes the protected attribute from the features. ECL = sum of predicted default probability × LGD × EAD (assumed LGD: HELOC 0.45, German 1.0, Lending Club 0.85; EAD = 1), shown per applicant and relative to observed loss (bad count × LGD × EAD); values above 1 mean over-provisioning. Profit per applicant at the 0.5 cutoff follows Verbraken et al. (2014): ROI = 0.2664, mean loss given default = 0.275 (point masses 0.55 at 0 and 0.10 at 1, uniform otherwise); it is per applicant, not per EUR issued, because loan principal is not available for all datasets.
