# Loan Default Risk Checker v2: Leakage-Aware, Cost-Sensitive, Explainable ML with CI/CD

**Author:** Muhammad Mohtasim Abbasi (BSSE-7-A, 232043). DevOps Lab, Air University Islamabad.
**Repository:** https://github.com/mohtasim01/loan-default-app
**Live frontend (GitHub Pages):** https://mohtasim01.github.io/loan-default-app/

You enter a loan application in an **Angular** form. A **Flask** API returns:
- the default probability from **our leakage-aware, cost-sensitive XGBoost model**;
- the **top factors behind the prediction** (TreeSHAP);
- the prediction of a **paper-style model** trained on the leaky data, for comparison.

| Item | Details |
|---|---|
| Dataset | [Kaggle Loan Default Dataset (yasserh)](https://www.kaggle.com/datasets/yasserh/loan-default-dataset). 148,670 rows × 34 columns, CC0 licence |
| Base paper | Khoong et al. (2025), *Financial Institutions Loan Default Prediction Using ML Models*, JWMFP Vol. 12. **Reproduced within ±0.03** |
| Novelty | Found label leakage in the dataset: the EQUI bureau and missing LTV/property value are 99.98% default, and a one-line rule gets 87% accuracy. We built an honest benchmark (XGBoost AUC 0.898 → 0.810), cost-sensitive thresholds (recall 0.37 → 0.66, cost −19%) and SHAP explanations, with tests that guard against the leakage returning |
| Deployed model | v2 leakage-aware XGBoost, threshold 0.17. Test set: recall 0.644, AUC 0.818 |
| Stack | Python, XGBoost, scikit-learn, Flask, Angular 22, Node 24, pytest, GitHub Actions, GitHub Pages |

Full write-up: **`docs/NOVELTY.md`**. Paper reproduction: **`docs/LAB2_RESULTS.md`**. Final documents
(research paper, demo report, Roman-Urdu script): **`docs/final/`**.

## Project structure
```
backend/
  app.py                 Flask API (/health, /schema, /model-info, /predict)
  preprocess.py          shared encoder + SHAP aggregation (used by training AND serving)
  models/                leakage_aware_xgb.json, paper_baseline_xgb.json, model_card.json
  tests/                 15 pytest tests (API, leakage guard-rails, encoder, structure)
  requirements.txt       runtime: flask, numpy, xgboost (+ pytest, requests)
  requirements-ml.txt    + pandas, scikit-learn, imbalanced-learn, matplotlib (research scripts)
notebooks/
  train_and_compare.py   1) reproduce the base paper (5 models) -> docs/paper_vs_ours.csv
  novelty_experiments.py 2) leakage audit, honest benchmark, cost-sensitive, SHAP -> docs/novelty/
  train_deploy_models.py 3) train + export the two served models, form schema, test payloads
  common.py              shared data functions (paper protocol, leakage audit)
frontend/                Angular app (form, demo buttons, explanation bars, model card)
docs/                    results, figures, screenshots, guides, final documents
```

## Run locally (Windows, two terminals)
**Terminal 1, backend:**
```powershell
py -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\app.py                      # http://127.0.0.1:5000/health
```
**Terminal 2, frontend:**
```powershell
cd frontend ; npm install
ng serve --open --proxy-config proxy.conf.json     # http://localhost:4200
```
Click **Low-risk borrower**, **High-risk borrower** or **Leakage demo**.

**Use the GitHub Pages frontend with your local backend:** start Terminal 1, then open the Pages link.
The page calls `http://127.0.0.1:5000` directly; CORS is enabled. Chrome may ask you to allow local
network access; click **Allow**.

**Re-run the research (optional):**
```powershell
pip install -r backend\requirements-ml.txt
python notebooks\train_and_compare.py
python notebooks\novelty_experiments.py
python notebooks\train_deploy_models.py
```
These need `data\Loan_Default.csv` from Kaggle.

## Tests
```powershell
python -m pytest -q backend\tests          # 15 tests
```

## CI/CD
- `ci.yml` runs on every push and pull request: backend tests (all 15) and the Angular production build.
- `pages.yml` builds Angular and deploys it to GitHub Pages.

## Windows note
If Windows **Smart App Control** blocks Python DLLs ("An Application Control policy has blocked this
file"), the API is now lighter: it needs only numpy + xgboost + flask, with no pandas. If it is still
blocked, run the backend in WSL (Ubuntu) or turn Smart App Control off. See `docs/final/` for details.

## Disclaimer
Teaching and research prototype. Not a real credit-decision system.
