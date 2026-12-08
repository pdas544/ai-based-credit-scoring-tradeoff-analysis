**Table 1. Dataset summary**

| Dataset Name   |   Raw Sample (N) |   Processed Features | Default Rate (%)   | Protected Attribute                   | Protected Group (n, %)   | Default Rate Protected (%)   | Default Rate Non-protected (%)   |
|:---------------|-----------------:|---------------------:|:-------------------|:--------------------------------------|:-------------------------|:-----------------------------|:---------------------------------|
| FICO HELOC     |           10,459 |                   57 | 52.19%             | None (no demographic attributes)      | –                        | –                            | –                                |
| German Credit  |            1,000 |                   20 | 30.00%             | Age < 25                              | 150 (15.0%)              | 41.33%                       | 28.00%                           |
| Lending Club   |           99,999 |                   50 | 19.61%             | State group (majority-minority proxy) | 13,698 (13.7%)           | 19.53%                       | 19.62%                           |
| Lending Club   |           99,999 |                   50 | 19.61%             | Credit history < 10 yrs (age proxy)   | 16,722 (16.7%)           | 21.49%                       | 19.23%                           |

*Note.* Bad rate = share of target = 1. Lending Club figures refer to the 100,000-row stratified sample; protected-group rates are on the processed data.
