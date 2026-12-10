# Novelty: Leakage-Aware, Cost-Sensitive and Explainable Loan Default Prediction

All numbers below are produced by `notebooks/novelty_experiments.py` (E1–E5) and
`notebooks/train_deploy_models.py` (the deployed model). Raw tables and figures are in `docs/novelty/`.

## 1. Research gap
The base paper (Khoong et al., 2025) reports up to 89.7% accuracy (XGBoost) on the Kaggle Loan Default
Dataset. We reproduced it within ±0.03 on every metric. A TreeSHAP explanation of the reproduced model,
however, showed that one feature, `credit_type` (the name of the credit bureau), carries about three times
more weight than any real borrower attribute. That led to a systematic leakage audit.

## 2. Findings (E1, E2)
| Evidence | Value |
|---|---|
| Defaulted loans that have a missing `Interest_rate_spread` | **36,639 of 36,639 (100%)**. The paper drops this column (correctly) |
| Rows with credit bureau **EQUI**, or a missing **LTV / property value** | **15,300 rows, 99.98% default** |
| Default rate of every other loan | 16.0%, and it is the same for every other bureau (CIB 15.8%, CRIF 16.2%, EXP 16.0%) |
| Share of the paper's cleaned data that is EQUI | 11.8% of 121,227 rows |
| **A one-line rule "EQUI → default" (no ML)** on the paper's data | **87.0% accuracy**, precision 0.9999 |

A bureau name cannot make default certain in the real world. This block is a data-collection artefact
(probably a separately appended batch of defaulted loans with incomplete fields). It is **label leakage**
(Kaufman et al., 2012), and the base paper did not remove it.

## 3. Contributions
**C1. Leakage audit + honest benchmark (E1–E3).** The paper's protocol and its five models, re-run with
the artefact rows removed:

| Model | AUC: paper data → leakage-free | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.753 → 0.719 | 0.230 → 0.108 | 0.339 → 0.185 |
| KNN | 0.815 → 0.667 | 0.565 → 0.167 | 0.660 → 0.254 |
| Decision Tree | 0.865 → 0.758 | 0.586 → 0.250 | 0.722 → 0.375 |
| Random Forest | 0.889 → 0.794 | 0.606 → 0.296 | 0.735 → 0.428 |
| **XGBoost** | **0.898 → 0.810** | **0.636 → 0.326** | **0.757 → 0.463** |

The ranking of the models is unchanged, but the true discriminative power is much lower than reported.
Accuracy hides this, because always predicting "repaid" already scores 84% on the clean data.

**C2. Cost-sensitive learning (E4, 5 seeds, mean ± sd, leakage-free data).** Cost = 5×FN + 1×FP.

| Method | Recall | Precision | F1 | AUC | Missed defaulters | Expected cost |
|---|---|---|---|---|---|---|
| A. Baseline XGBoost, t = 0.50 | 0.365 ± 0.005 | 0.805 | 0.502 | 0.820 | 2,710 | 13,930 |
| B. Class weighting | 0.636 ± 0.005 | 0.429 | 0.512 | 0.817 | 1,552 | 11,382 |
| C. SMOTE | 0.363 ± 0.008 | 0.807 | 0.501 | 0.821 | 2,718 | 13,962 |
| **D. Cost-tuned threshold (t ≈ 0.17)** | **0.656 ± 0.021** | 0.416 | 0.508 | 0.820 | **1,470** | **11,294** |
| E. Weighting + threshold | 0.651 ± 0.017 | 0.415 | 0.506 | 0.817 | 1,490 | 11,393 |

The cost-tuned threshold catches **80% more defaulters** (recall 0.365 → 0.656), reduces missed defaulters
by **45.8%** and lowers expected cost by **18.9%**, without retraining the model. SMOTE gives no benefit for
gradient-boosted trees. The threshold is always chosen on validation data, never on the test set.
A sensitivity analysis (`E4_cost_ratio_sensitivity.csv`) shows how the threshold moves as the cost ratio
goes from 1 to 10.

**C3. Explainability (E5 + API).** TreeSHAP (Lundberg et al., 2020), computed with XGBoost's built-in
`pred_contribs`:
- The leaky model's top feature is `credit_type` (mean |SHAP| 1.50).
- The leakage-aware model relies on LTV, income, DTI, application channel and loan amount, which are
  meaningful borrower and loan characteristics.

Every API prediction returns its top-6 factors, which the UI shows as "increases / decreases risk" bars.

**C4. Deployment and guard-rails (MLOps).**
- **API:** the Flask API serves the leakage-aware model (v2, threshold 0.17) and, for comparison, a
  paper-style model.
- **Portable artifacts:** models are saved as portable XGBoost JSON plus a JSON model card, with no pickles.
  The API therefore needs only flask, numpy and xgboost.
- **Leakage guard-rail tests:** CI runs tests that fail if the leakage returns: leaky columns used, the
  bureau used by our model, or the bureau-only change no longer flipping the paper-style model.
- **UI demo:** a "Leakage demo" changes only the bureau to EQUI. The paper-style model jumps from 6% to
  ~100% default; our model stays at 6%.

## 4. Deployed model (hold-out test set, leakage-free data)
| Model | Threshold | Recall | Precision | F1 | AUC | Missed defaulters | Cost |
|---|---|---|---|---|---|---|---|
| Leakage-aware XGBoost (ours, v2) | 0.17 | 0.644 | 0.417 | 0.506 | 0.818 | 1,520 | 11,446 |

## 5. Limitations
- The cost ratio 5:1 is an assumption; banks would set their own.
- The meaning of some anonymised codes (`p1–p4`, `l1/l2`, `type1–3`) is unknown.
- After removing the artefact, the true signal in the dataset is moderate (AUC ≈ 0.82).
- The base paper's IQR outlier removal is applied before the train/test split. We kept it for the
  reproduction, but our deployment protocol does not filter the test set.

## 6. References
1. Khoong, T. W., et al. (2025). Financial Institutions Loan Default Prediction Using Machine Learning Models. *Journal of Wealth Management & Financial Planning*, 12.
2. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4), Article 15. doi:10.1145/2382577.2382579
3. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
4. Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research*, 247(1), 124–136.
5. Elkan, C. (2001). The foundations of cost-sensitive learning. *Proc. IJCAI*, 973–978.
6. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357.
7. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD*, 785–794.
8. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
9. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
10. Bussmann, N., Giudici, P., Marinelli, D., & Papenbrock, J. (2021). Explainable machine learning in credit risk management. *Computational Economics*, 57(1), 203–216.
11. Liashkov, M., et al. (2026). PaMIR: Open benchmark of public credit-default datasets. arXiv:2610.03259.
12. Regulation (EU) 2024/1689 (Artificial Intelligence Act), Annex III, point 5(b).
