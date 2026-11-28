# Problem Set 5: Right 93% of the Time

## Objective
I audited a credit-default scoring problem at ~7% prevalence to show why a 93% accuracy headline is indistinguishable from approving every applicant, compared regularised linear models against a Random Forest, and derived a calibrated, cost-optimal decline threshold.

## Methodology
* Simulated 6,000 loan applications with 12 predictors (5 true credit-risk drivers and 7 irrelevant noise features) at 6.9% default prevalence, performing a stratified 75/25 split (4,500 train, 1,500 test) before any inspection or fitting.
* Established the majority-class null baseline (approving everyone) as the accuracy floor.
* Fitted plain logistic regression alongside 5-fold cross-validated LASSO (L1) and Ridge (L2) models inside standardized pipelines, comparing zeroed features against the known irrelevant predictors.
* Fitted a 500-tree Random Forest with `oob_score=True`, reconciled OOB and test accuracy, compared test metrics against the penalised logistic model, and contrasted training MDI with test-set permutation importance.
* Evaluated the selected model with confusion matrices, precision, recall, F1, ROC-AUC, and PR-AUC, then built a principal-weighted expected-cost curve (60% principal loss on missed defaults vs. 10% on false declines: 8% margin + 2% reputational cost) and swept cost ratios from 2:1 to 20:1.
* Tested the forest-vs-logistic accuracy gap using exact binomial McNemar's test and verified probability calibration with a 10-bin quantile reliability diagram, Murphy Brier decomposition, and leak-free 5-fold CV Platt scaling and isotonic regression.

## Key Findings
* Approving everyone scores 93.13% test accuracy while catching 0 of 103 defaults and losing $966.26 per application ($1,449.4k across 1,500 test loans).
* Cross-validated LASSO (min-CV, C = 0.1512) zeroed 3/7 irrelevant features and 0/5 true features (LASSO 1-SE zeroed 7/7 noise and 0/5 true; Ridge zeroed 0) and outperformed the 500-tree Random Forest across every metric (93.87% vs. 93.00% accuracy, 0.8269 vs. 0.7953 ROC-AUC, 0.3635 vs. 0.2757 PR-AUC, 0.1958 vs. 0.2103 log-loss).
* Exact binomial McNemar's test on the 15 discordant test rows (b = 1 for forest, c = 14 for LASSO) confirmed the logistic model's advantage is statistically significant (p = 0.0010), while permutation importance exposed MDI's inflation of continuous noise features.
* Moving from the default 0.50 cutoff to the cost-optimal threshold (t* = 0.148, matching the Bayes rule 1 / (1 + R) = 0.1429 at a 6:1 cost ratio) lowered test expected loss from $829.62/app to $627.17/app—saving $508.6k vs. the null model and $303.7k vs. t = 0.50—even though raw accuracy dropped to 88.60%.
* Calibration checks confirmed LASSO (min-CV) is natively well-calibrated (Brier 0.0532, Reliability 0.0001), validating t* = 0.148 without post-hoc rescaling.
