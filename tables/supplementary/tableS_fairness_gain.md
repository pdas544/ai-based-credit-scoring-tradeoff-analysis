**Table S5. Fairness gain vs. accuracy and recourse cost**

| dataset      | mode           | model   | mitigation               |   delta_eod |   delta_accuracy |   delta_proximity |   efficiency |   base_eod |   new_eod |   base_accuracy |   new_accuracy |
|:-------------|:---------------|:--------|:-------------------------|------------:|-----------------:|------------------:|-------------:|-----------:|----------:|----------------:|---------------:|
| german       | unaware        | xgb     | disparate_impact_remover |      0.0188 |           0.001  |           -0.0031 |       4.5915 |     0.0481 |    0.0293 |          0.741  |         0.742  |
| german       | unaware        | lr      | disparate_impact_remover |     -0.0472 |          -0.019  |            0.0004 |       2.4313 |     0.0312 |    0.0783 |          0.726  |         0.707  |
| german       | unaware        | lgb     | reweighing               |      0.0158 |          -0.005  |           -0.0028 |       2.0242 |     0.0336 |    0.0178 |          0.754  |         0.749  |
| german       | with-protected | lr      | disparate_impact_remover |     -0.0494 |          -0.016  |           -0.0273 |       1.1409 |     0.0289 |    0.0783 |          0.723  |         0.707  |
| german       | with-protected | xgb     | reweighing               |     -0.0148 |          -0.014  |           -0.0017 |       0.9444 |     0.0278 |    0.0426 |          0.752  |         0.738  |
| german       | with-protected | mlp     | reweighing               |     -0.0267 |           0.005  |           -0.026  |       0.8622 |     0.0576 |    0.0843 |          0.71   |         0.715  |
| german       | unaware        | mlp     | reweighing               |     -0.0192 |          -0.028  |           -0.0042 |       0.5954 |     0.0663 |    0.0855 |          0.681  |         0.653  |
| german       | unaware        | xgb     | reweighing               |      0.012  |          -0.014  |           -0.0084 |       0.536  |     0.0481 |    0.0361 |          0.741  |         0.727  |
| german       | unaware        | mlp     | disparate_impact_remover |     -0.0161 |           0.016  |           -0.0188 |       0.4637 |     0.0663 |    0.0825 |          0.681  |         0.697  |
| lending_club | unaware        | xgb     | reweighing               |      0.0019 |           0.0039 |            0.0015 |       0.3477 |     0.0143 |    0.0125 |          0.6574 |         0.6613 |
| german       | with-protected | mlp     | disparate_impact_remover |     -0.0249 |          -0.013  |           -0.0622 |       0.3312 |     0.0576 |    0.0825 |          0.71   |         0.697  |
| german       | unaware        | lr      | reweighing               |     -0.0173 |          -0.001  |            0.0656 |       0.2601 |     0.0312 |    0.0485 |          0.726  |         0.725  |
| lending_club | with-protected | xgb     | reweighing               |      0.0028 |           0.0029 |           -0.0135 |       0.1695 |     0.0167 |    0.0139 |          0.6673 |         0.6702 |
| german       | with-protected | lgb     | disparate_impact_remover |     -0.0031 |          -0.019  |            0.005  |       0.1281 |     0.0314 |    0.0344 |          0.755  |         0.736  |
| german       | with-protected | lgb     | reweighing               |      0.0014 |          -0.012  |            0.0013 |       0.104  |     0.0314 |    0.03   |          0.755  |         0.743  |
| german       | with-protected | xgb     | disparate_impact_remover |     -0.0015 |          -0.01   |            0.0076 |       0.0865 |     0.0278 |    0.0293 |          0.752  |         0.742  |
| lending_club | with-protected | lgb     | reweighing               |      0.0009 |           0.007  |           -0.0039 |       0.0848 |     0.0144 |    0.0135 |          0.6718 |         0.6788 |
| german       | with-protected | lr      | reweighing               |     -0.004  |           0.002  |            0.0503 |       0.0765 |     0.0289 |    0.0329 |          0.723  |         0.725  |
| lending_club | unaware        | mlp     | reweighing               |     -0.0059 |           0.0089 |           -0.0706 |       0.0742 |     0.0182 |    0.0241 |          0.6451 |         0.654  |
| german       | unaware        | lgb     | disparate_impact_remover |     -0.0008 |          -0.018  |           -0.0017 |       0.0421 |     0.0336 |    0.0344 |          0.754  |         0.736  |
| lending_club | unaware        | lgb     | reweighing               |     -0.0005 |           0.0092 |           -0.0053 |       0.0378 |     0.0126 |    0.0131 |          0.6568 |         0.6659 |
| lending_club | with-protected | lr      | reweighing               |     -0.0012 |           0.0006 |            0.0361 |       0.0331 |     0.0127 |    0.014  |          0.6462 |         0.6468 |
| lending_club | unaware        | lr      | reweighing               |     -0.0011 |          -0.0003 |           -0.0751 |       0.0142 |     0.0104 |    0.0114 |          0.6442 |         0.6439 |
| lending_club | with-protected | mlp     | reweighing               |     -0      |           0.0091 |           -0.0159 |       0.0012 |     0.0168 |    0.0168 |          0.6384 |         0.6475 |
