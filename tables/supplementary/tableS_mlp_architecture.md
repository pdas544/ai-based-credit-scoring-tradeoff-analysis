**Table S6. MLP architecture ablation**

| Dataset             | Architecture            |   ROC-AUC |   ECE |
|:--------------------|:------------------------|----------:|------:|
| FICO HELOC          | (64)                    |     0.791 | 0.028 |
| FICO HELOC          | (128, 64)               |     0.791 | 0.019 |
| FICO HELOC          | (128, 64, 32) [default] |     0.788 | 0.014 |
| FICO HELOC          | (256, 128, 64)          |     0.793 | 0.017 |
| South German Credit | (64)                    |     0.74  | 0.175 |
| South German Credit | (128, 64)               |     0.75  | 0.153 |
| South German Credit | (128, 64, 32) [default] |     0.743 | 0.18  |
| South German Credit | (256, 128, 64)          |     0.758 | 0.183 |
| Lending Club        | (64)                    |     0.675 | 0.281 |
| Lending Club        | (128, 64)               |     0.669 | 0.292 |
| Lending Club        | (128, 64, 32) [default] |     0.665 | 0.267 |
| Lending Club        | (256, 128, 64)          |     0.671 | 0.258 |

*Note.* Single seed, out-of-fold, unaware setting; Lending Club on a 20,000-row stratified subsample.
