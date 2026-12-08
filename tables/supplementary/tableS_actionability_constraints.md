**Table S3. Actionability constraints per feature**

| dataset      | feature                                                  | mutable   | direction     |
|:-------------|:---------------------------------------------------------|:----------|:--------------|
| Heloc        | ExternalRiskEstimate                                     | Yes       | increase only |
| Heloc        | MSinceOldestTradeOpen                                    | No        | any / free    |
| Heloc        | MSinceMostRecentTradeOpen                                | Yes       | any / free    |
| Heloc        | AverageMInFile                                           | No        | any / free    |
| Heloc        | NumSatisfactoryTrades                                    | Yes       | increase only |
| Heloc        | NumTrades60Ever2DerogPubRec                              | No        | increase only |
| Heloc        | NumTrades90Ever2DerogPubRec                              | No        | increase only |
| Heloc        | PercentTradesNeverDelq                                   | Yes       | increase only |
| Heloc        | MSinceMostRecentDelq                                     | Yes       | any / free    |
| Heloc        | MaxDelq2PublicRecLast12M                                 | Yes       | any / free    |
| Heloc        | MaxDelqEver                                              | No        | any / free    |
| Heloc        | NumTotalTrades                                           | Yes       | increase only |
| Heloc        | NumTradesOpeninLast12M                                   | Yes       | increase only |
| Heloc        | PercentInstallTrades                                     | Yes       | increase only |
| Heloc        | MSinceMostRecentInqexcl7days                             | Yes       | any / free    |
| Heloc        | NumInqLast6M                                             | Yes       | any / free    |
| Heloc        | NumInqLast6Mexcl7days                                    | Yes       | any / free    |
| Heloc        | NetFractionRevolvingBurden                               | Yes       | any / free    |
| Heloc        | NetFractionInstallBurden                                 | Yes       | any / free    |
| Heloc        | NumRevolvingTradesWBalance                               | Yes       | increase only |
| Heloc        | NumInstallTradesWBalance                                 | Yes       | increase only |
| Heloc        | NumBank2NatlTradesWHighUtilization                       | Yes       | increase only |
| Heloc        | PercentTradesWBalance                                    | Yes       | increase only |
| Heloc        | ExternalRiskEstimate_flag_no_record                      | Yes       | increase only |
| Heloc        | MSinceOldestTradeOpen_flag_no_record                     | Yes       | any / free    |
| Heloc        | MSinceMostRecentTradeOpen_flag_no_record                 | Yes       | any / free    |
| Heloc        | AverageMInFile_flag_no_record                            | Yes       | any / free    |
| Heloc        | NumSatisfactoryTrades_flag_no_record                     | Yes       | increase only |
| Heloc        | NumTrades60Ever2DerogPubRec_flag_no_record               | Yes       | increase only |
| Heloc        | NumTrades90Ever2DerogPubRec_flag_no_record               | Yes       | increase only |
| Heloc        | PercentTradesNeverDelq_flag_no_record                    | Yes       | increase only |
| Heloc        | MSinceMostRecentDelq_flag_no_record                      | Yes       | any / free    |
| Heloc        | MaxDelq2PublicRecLast12M_flag_no_record                  | Yes       | any / free    |
| Heloc        | MaxDelqEver_flag_no_record                               | Yes       | any / free    |
| Heloc        | NumTotalTrades_flag_no_record                            | Yes       | increase only |
| Heloc        | NumTradesOpeninLast12M_flag_no_record                    | Yes       | increase only |
| Heloc        | PercentInstallTrades_flag_no_record                      | Yes       | increase only |
| Heloc        | MSinceMostRecentInqexcl7days_flag_no_record              | Yes       | any / free    |
| Heloc        | NumInqLast6M_flag_no_record                              | Yes       | any / free    |
| Heloc        | NumInqLast6Mexcl7days_flag_no_record                     | Yes       | any / free    |
| Heloc        | NetFractionRevolvingBurden_flag_no_record                | Yes       | any / free    |
| Heloc        | NetFractionInstallBurden_flag_no_record                  | Yes       | any / free    |
| Heloc        | NumRevolvingTradesWBalance_flag_no_record                | Yes       | increase only |
| Heloc        | NumInstallTradesWBalance_flag_no_record                  | Yes       | increase only |
| Heloc        | NumBank2NatlTradesWHighUtilization_flag_no_record        | Yes       | increase only |
| Heloc        | PercentTradesWBalance_flag_no_record                     | Yes       | increase only |
| Heloc        | MSinceOldestTradeOpen_flag_no_usable_record              | Yes       | any / free    |
| Heloc        | MSinceMostRecentDelq_flag_no_usable_record               | Yes       | any / free    |
| Heloc        | MSinceMostRecentInqexcl7days_flag_no_usable_record       | Yes       | any / free    |
| Heloc        | NetFractionRevolvingBurden_flag_no_usable_record         | Yes       | any / free    |
| Heloc        | NetFractionInstallBurden_flag_no_usable_record           | Yes       | any / free    |
| Heloc        | NumRevolvingTradesWBalance_flag_no_usable_record         | Yes       | increase only |
| Heloc        | NumInstallTradesWBalance_flag_no_usable_record           | Yes       | increase only |
| Heloc        | NumBank2NatlTradesWHighUtilization_flag_no_usable_record | Yes       | increase only |
| Heloc        | PercentTradesWBalance_flag_no_usable_record              | Yes       | increase only |
| Heloc        | MSinceMostRecentDelq_flag_cond_not_satisfied             | Yes       | any / free    |
| Heloc        | MSinceMostRecentInqexcl7days_flag_cond_not_satisfied     | Yes       | any / free    |
| German       | status                                                   | Yes       | any / free    |
| German       | duration                                                 | Yes       | decrease only |
| German       | credit_history                                           | Yes       | any / free    |
| German       | purpose                                                  | Yes       | any / free    |
| German       | amount                                                   | Yes       | decrease only |
| German       | savings                                                  | Yes       | increase only |
| German       | employment_duration                                      | Yes       | decrease only |
| German       | installment_rate                                         | Yes       | decrease only |
| German       | personal_status_sex                                      | Yes       | any / free    |
| German       | other_debtors                                            | Yes       | any / free    |
| German       | present_residence                                        | Yes       | any / free    |
| German       | property                                                 | Yes       | any / free    |
| German       | other_installment_plans                                  | Yes       | any / free    |
| German       | housing                                                  | Yes       | any / free    |
| German       | number_credits                                           | Yes       | decrease only |
| German       | job                                                      | Yes       | any / free    |
| German       | people_liable                                            | Yes       | decrease only |
| German       | telephone                                                | Yes       | any / free    |
| German       | foreign_worker                                           | Yes       | any / free    |
| Lending_Club | annual_inc                                               | Yes       | increase only |
| Lending_Club | dti                                                      | Yes       | decrease only |
| Lending_Club | emp_length_missing                                       | Yes       | any / free    |
| Lending_Club | installment                                              | Yes       | any / free    |
| Lending_Club | loan_amnt                                                | Yes       | decrease only |
| Lending_Club | mort_acc                                                 | Yes       | any / free    |
| Lending_Club | mort_acc_missing                                         | Yes       | any / free    |
| Lending_Club | open_acc                                                 | Yes       | decrease only |
| Lending_Club | pub_rec                                                  | Yes       | any / free    |
| Lending_Club | pub_rec_bankruptcies                                     | Yes       | decrease only |
| Lending_Club | revol_bal                                                | Yes       | any / free    |
| Lending_Club | revol_util                                               | Yes       | decrease only |
| Lending_Club | total_acc                                                | Yes       | any / free    |
| Lending_Club | term_ 60 months                                          | Yes       | any / free    |
| Lending_Club | emp_length_10+ years                                     | Yes       | any / free    |
| Lending_Club | emp_length_2 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_3 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_4 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_5 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_6 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_7 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_8 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_9 years                                       | Yes       | any / free    |
| Lending_Club | emp_length_< 1 year                                      | Yes       | any / free    |
| Lending_Club | emp_length_Unknown                                       | Yes       | any / free    |
| Lending_Club | home_ownership_MORTGAGE                                  | Yes       | any / free    |
| Lending_Club | home_ownership_NONE                                      | Yes       | any / free    |
| Lending_Club | home_ownership_OTHER                                     | Yes       | any / free    |
| Lending_Club | home_ownership_OWN                                       | Yes       | any / free    |
| Lending_Club | home_ownership_RENT                                      | Yes       | any / free    |
| Lending_Club | verification_status_Source Verified                      | Yes       | any / free    |
| Lending_Club | verification_status_Verified                             | Yes       | any / free    |
| Lending_Club | purpose_credit_card                                      | Yes       | any / free    |
| Lending_Club | purpose_debt_consolidation                               | Yes       | any / free    |
| Lending_Club | purpose_educational                                      | Yes       | any / free    |
| Lending_Club | purpose_home_improvement                                 | Yes       | any / free    |
| Lending_Club | purpose_house                                            | Yes       | any / free    |
| Lending_Club | purpose_major_purchase                                   | Yes       | any / free    |
| Lending_Club | purpose_medical                                          | Yes       | any / free    |
| Lending_Club | purpose_moving                                           | Yes       | any / free    |
| Lending_Club | purpose_other                                            | Yes       | any / free    |
| Lending_Club | purpose_renewable_energy                                 | Yes       | any / free    |
| Lending_Club | purpose_small_business                                   | Yes       | any / free    |
| Lending_Club | purpose_vacation                                         | Yes       | any / free    |
| Lending_Club | purpose_wedding                                          | Yes       | any / free    |
| Lending_Club | initial_list_status_w                                    | Yes       | any / free    |
| Lending_Club | application_type_INDIVIDUAL                              | No        | any / free    |
| Lending_Club | application_type_JOINT                                   | No        | any / free    |
