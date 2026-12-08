**Table 2. Fairness processors evaluated**

| Fairness processor            | Stage           | Criterion targeted                      | Reference                                       | Implementation in this study                                          |
|:------------------------------|:----------------|:----------------------------------------|:------------------------------------------------|:----------------------------------------------------------------------|
| Baseline (unconstrained)      | –               | –                                       | –                                               | Reference model for all comparisons                                   |
| Reweighing                    | Pre-processing  | Independence                            | Calders et al. (2009); Kamiran & Calders (2012) | Instance weights from group-by-class frequencies                      |
| Disparate impact remover      | Pre-processing  | Independence                            | Feldman et al. (2015)                           | Repair of feature distributions across groups; proxy features removed |
| Adversarial debiasing         | In-processing   | Separation                              | Zhang et al. (2018)                             | Sample-weight approximation, not an adversarial network               |
| Meta-fairness algorithm       | In-processing   | Independence / separation / sufficiency | Celis et al. (2019)                             | Sample-weight approximation of the constrained meta-algorithm         |
| Reject option classification  | Post-processing | Independence / separation               | Kamiran et al. (2012)                           | Relabelling inside an uncertainty band around the cutoff              |
| Equalized odds post-processor | Post-processing | Separation                              | Hardt et al. (2016)                             | Group-specific cutoffs on the baseline scores                         |
