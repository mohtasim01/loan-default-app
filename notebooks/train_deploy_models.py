"""
Train and export the two models served by the Flask API.
Run from project root:   python notebooks/train_deploy_models.py

1. leakage_aware  (OUR model, v2)  - artefact rows removed, leaky columns + credit_type dropped,
                                     XGBoost, decision threshold tuned on VALIDATION for cost.
2. paper_baseline (comparison)     - what the base paper's approach learns: trained on the leaky
                                     data (credit_type kept, artefact rows kept), threshold 0.5.

Each model is saved as  backend/models/<name>.json        (XGBoost native JSON - portable)
                  and   backend/models/model_card.json    (encoder, threshold, metrics, metadata)
Also writes the Angular form schema, the API test payloads and docs/novelty/deployed_model.json.
"""
import json
from datetime import date

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from common import ROOT, SEED, TARGET, PAPER_DROP, artefact_mask, load_raw, records
from preprocess import TabularEncoder

MODELS = ROOT / "backend" / "models"
MODELS.mkdir(parents=True, exist_ok=True)
COST_FN, COST_FP = 5, 1

raw = load_raw()
art = artefact_mask(raw)
base_df = raw.drop(columns=PAPER_DROP)                       # paper's column drops
INPUTS = [c for c in base_df.columns if c != TARGET]         # 25 raw form fields
NUMERIC = base_df[INPUTS].select_dtypes(include="number").columns.tolist()
CATEGORICAL = [c for c in INPUTS if c not in NUMERIC]


def evaluate(y, prob, t):
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred), auc=roc_auc_score(y, prob),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                expected_cost=int(fn * COST_FN + fp * COST_FP))


def xgb():
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                         eval_metric="logloss", random_state=SEED, n_jobs=-1)


def train(df, numeric, categorical, tune_threshold):
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    tr, va = train_test_split(tr, test_size=0.25, random_state=SEED, stratify=tr[TARGET])
    cols = numeric + categorical
    enc = TabularEncoder(numeric, categorical).fit(records(tr, cols))
    model = xgb().fit(enc.transform(records(tr, cols)), tr[TARGET].values)
    threshold = 0.5
    if tune_threshold:
        pv = model.predict_proba(enc.transform(records(va, cols)))[:, 1]
        yv = va[TARGET].values
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        costs = [((pv < t) & (yv == 1)).sum() * COST_FN + ((pv >= t) & (yv == 0)).sum() * COST_FP
                 for t in grid]
        threshold = float(grid[int(np.argmin(costs))])
    pt = model.predict_proba(enc.transform(records(te, cols)))[:, 1]
    return model, enc, threshold, evaluate(te[TARGET].values, pt, threshold), te


# ---------------------------------------------------------------- our model
clean = base_df[~art].reset_index(drop=True)
num_ours = NUMERIC
cat_ours = [c for c in CATEGORICAL if c != "credit_type"]
ours, enc_ours, t_ours, m_ours, test_ours = train(clean, num_ours, cat_ours, tune_threshold=True)
ours.get_booster().save_model(str(MODELS / "leakage_aware_xgb.json"))
print("Leakage-aware model  threshold", t_ours, {k: round(v, 4) for k, v in m_ours.items()})

# ------------------------------------------------------- paper-style model
paper, enc_paper, t_paper, m_paper, _ = train(base_df, NUMERIC, CATEGORICAL, tune_threshold=False)
paper.get_booster().save_model(str(MODELS / "paper_baseline_xgb.json"))
print("Paper-baseline model threshold", t_paper, {k: round(v, 4) for k, v in m_paper.items()})

# --------------------------------------------------------------- model card
card = {
    "inputs": INPUTS,
    "trained_on": str(date.today()),
    "dataset": "Kaggle Loan Default Dataset (yasserh), 148,670 rows x 34 columns",
    "cost_assumption": {"false_negative": COST_FN, "false_positive": COST_FP},
    "models": {
        "leakage_aware": {
            "file": "leakage_aware_xgb.json", "version": "2.0",
            "title": "Leakage-aware, cost-sensitive XGBoost (ours)",
            "threshold": t_ours, "encoder": enc_ours.to_dict(), "test_metrics": m_ours,
            "training_rows": int(len(clean)),
            "notes": "15,300 label-determining artefact rows removed; rate_of_interest, "
                     "Interest_rate_spread, Upfront_charges and credit_type are not used; "
                     "threshold chosen on validation data to minimise 5*FN + 1*FP.",
        },
        "paper_baseline": {
            "file": "paper_baseline_xgb.json", "version": "1.0",
            "title": "Paper-style XGBoost trained on the leaky data (comparison only)",
            "threshold": t_paper, "encoder": enc_paper.to_dict(), "test_metrics": m_paper,
            "training_rows": int(len(base_df)),
            "notes": "Keeps the artefact rows and credit_type, like the base paper.",
        },
    },
}
(MODELS / "model_card.json").write_text(json.dumps(card, indent=2, default=float))
(ROOT / "docs" / "novelty" / "deployed_model.json").write_text(
    json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "encoder"}
                for k, v in card["models"].items()}, indent=2, default=float))

# ------------------------------------------------- form schema for Angular
LABELS = {"loan_limit": "Loan limit", "Gender": "Gender", "approv_in_adv": "Pre-approved",
          "loan_type": "Loan type", "loan_purpose": "Loan purpose",
          "Credit_Worthiness": "Credit worthiness", "open_credit": "Other open credit",
          "business_or_commercial": "Business / commercial use", "loan_amount": "Loan amount ($)",
          "term": "Term (months)", "Neg_ammortization": "Negative amortization",
          "interest_only": "Interest-only", "lump_sum_payment": "Balloon (lump-sum) payment",
          "property_value": "Property value ($)", "occupancy_type": "Occupancy",
          "total_units": "Housing units", "income": "Monthly income ($)",
          "credit_type": "Credit bureau", "Credit_Score": "Credit score",
          "co-applicant_credit_type": "Co-applicant bureau", "age": "Age group",
          "submission_of_application": "Application channel",
          "LTV": "Loan-to-value ratio (%)", "Region": "Region", "dtir1": "Debt-to-income ratio (%)"}
OPTION_LABELS = {
    "cf": "Conforming", "ncf": "Non-conforming (jumbo)", "pre": "Yes, pre-approved", "nopre": "No",
    "type1": "Type 1 (likely conventional)", "type2": "Type 2 (likely FHA)", "type3": "Type 3 (likely VA)",
    "p1": "Purpose p1", "p2": "Purpose p2", "p3": "Purpose p3", "p4": "Purpose p4",
    "l1": "Level l1", "l2": "Level l2", "opc": "Has open credit", "nopc": "No open credit",
    "b/c": "Business / commercial", "nob/c": "Personal", "neg_amm": "Yes", "not_neg": "No",
    "int_only": "Yes", "not_int": "No", "lpsm": "Yes", "not_lpsm": "No",
    "pr": "Primary residence", "sr": "Second home", "ir": "Investment property",
    "1U": "1 unit", "2U": "2 units", "3U": "3 units", "4U": "4 units",
    "CIB": "CIB", "CRIF": "CRIF", "EQUI": "Equifax (EQUI)", "EXP": "Experian (EXP)",
    "to_inst": "Directly to lender", "not_inst": "Through a third party",
}
schema = []
for c in INPUTS:
    col = base_df[c]
    if c in NUMERIC:
        lo, hi = float(np.nanmin(clean[c])), float(np.nanmax(clean[c]))
        schema.append(dict(name=c, label=LABELS.get(c, c), kind="number", min=lo, max=hi))
    else:
        opts = sorted(col.dropna().astype(str).unique().tolist())
        schema.append(dict(name=c, label=LABELS.get(c, c), kind="category",
                           options=[dict(value=o, label=OPTION_LABELS.get(o, o)) for o in opts]))
(ROOT / "docs" / "feature_schema.json").write_text(json.dumps(schema, indent=2))

# sample borrowers: one real low-risk test case, one real high-risk test case,
# and the low-risk one with ONLY the bureau changed to EQUI (leakage demo)
paper_ready = test_ours.dropna(subset=INPUTS)
low = paper_ready[paper_ready[TARGET] == 0].iloc[0]
X_hi = enc_ours.transform(records(paper_ready, num_ours + cat_ours))
p_hi = ours.predict_proba(X_hi)[:, 1]
hi_idx = int(np.argmin(np.abs(p_hi - 0.7) + (paper_ready[TARGET].values != 1) * 10))  # a real defaulter scored ~70%
high = paper_ready.iloc[hi_idx]


def as_payload(row):
    out = {}
    for c in INPUTS:
        v = row[c]
        out[c] = float(v) if c in NUMERIC else str(v)
    return out

samples = {"low_risk": as_payload(low), "high_risk": as_payload(high)}
samples["bureau_demo"] = dict(samples["low_risk"], credit_type="EQUI")
(ROOT / "backend" / "test_payload.json").write_text(json.dumps(samples["low_risk"], indent=2))
(ROOT / "backend" / "sample_payloads.json").write_text(json.dumps(samples, indent=2))
paper_ready.head(1)[INPUTS].to_csv(ROOT / "data" / "sample_inputs.csv", index=False)

ts = ["// AUTO-GENERATED by notebooks/train_deploy_models.py - raw inputs of the API",
      "export type Option = { value: string; label: string };",
      "export type Feature = {",
      "  name: string; label: string; kind: 'number' | 'category';",
      "  options?: Option[]; min?: number; max?: number;",
      "};", "",
      f"export const FEATURES: Feature[] = {json.dumps(schema, indent=2)};", "",
      "// Real test-set borrowers used by the demo buttons",
      f"export const SAMPLES: Record<string, Record<string, string | number>> = {json.dumps(samples, indent=2)};", ""]
(ROOT / "frontend" / "src" / "app" / "feature-schema.ts").write_text("\n".join(ts), encoding="utf-8")
print("Saved models, model_card.json, schema, payloads.")
