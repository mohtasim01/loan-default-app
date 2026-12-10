"""
NOVELTY EXPERIMENTS - "Leakage-aware, cost-sensitive and explainable loan default prediction"
Run from project root:   python notebooks/novelty_experiments.py      (about 3-5 minutes)

E1  Automated leakage audit            -> which groups determine the label by themselves?
E2  Shortcut baselines                 -> how far do 1-line rules (no ML) get on the paper's data?
E3  Honest benchmark (paper's 5 models)-> paper protocol WITH vs WITHOUT the artefact rows
E4  Cost-sensitive learning            -> baseline vs class weights vs SMOTE vs tuned threshold
                                          (5 random seeds, leakage-aware protocol)
E5  Explainability (TreeSHAP)          -> what each model really relies on (leaky vs leakage-aware)
All tables/figures are written to docs/novelty/.
"""
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, DMatrix

from common import (ROOT, SEED, TARGET, PAPER_DROP, artefact_mask, label_encode, leakage_audit,
                    load_raw, paper_clean, records)
from preprocess import TabularEncoder, aggregate_contributions

warnings.filterwarnings("ignore")
OUT = ROOT / "docs" / "novelty"
OUT.mkdir(parents=True, exist_ok=True)
COST_FN, COST_FP = 5, 1          # missing a defaulter costs 5x a wrongly rejected good borrower
BLUE, ORANGE, GREY, RED, GREEN = "#1d6fa5", "#d9822b", "#8a99a8", "#c0392b", "#1f8a4c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
summary: dict = {}
t0 = time.time()


def metrics(y, pred, prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0),
                Recall=recall_score(y, pred), F1=f1_score(y, pred), F2=fbeta_score(y, pred, beta=2),
                BalancedAcc=balanced_accuracy_score(y, pred), AUC=roc_auc_score(y, prob),
                PR_AUC=average_precision_score(y, prob), FN=int(fn), FP=int(fp),
                Cost=int(fn * COST_FN + fp * COST_FP))


raw = load_raw()
print("Raw data:", raw.shape, "default rate %.3f" % raw[TARGET].mean())

# ============================================================================ E1
audit = leakage_audit(raw)
audit.to_csv(OUT / "E1_leakage_audit.csv", index=False)
flagged = audit[audit.flagged]
print("\nE1 flagged groups:\n", flagged.to_string(index=False))
art = artefact_mask(raw)
summary["E1"] = {
    "flagged_groups": flagged.to_dict("records"),
    "all_defaults_have_missing_interest_spread": bool(
        raw.loc[raw[TARGET] == 1, "Interest_rate_spread"].isna().all()),
    "artefact_rows": int(art.sum()),
    "artefact_default_rate": float(raw.loc[art, TARGET].mean()),
    "rest_default_rate": float(raw.loc[~art, TARGET].mean()),
    "bureau_default_rates_outside_artefact": raw[~art].groupby("credit_type")[TARGET].mean().round(4).to_dict(),
}

fig, ax = plt.subplots(figsize=(8, 4.2))
show = audit[(audit.flagged) | (audit.group.isin(["CIB", "CRIF", "EXP"]) & (audit.feature == "credit_type"))]
labels = [f"{f} = {g}" for f, g in zip(show.feature, show.group)]
colors = [RED if fl else BLUE for fl in show.flagged]
ax.barh(labels[::-1], show.default_rate[::-1] * 100, color=colors[::-1])
ax.axvline(raw[TARGET].mean() * 100, color=GREY, ls="--", lw=1)
ax.text(raw[TARGET].mean() * 100 + 1, len(labels) - 0.6, "overall default rate 24.6%", color=GREY, fontsize=8)
ax.set_xlabel("Default rate of the group (%)")
ax.set_title("E1. Leakage audit: groups whose label is (almost) fully determined", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "E1_leakage_audit.png", dpi=160); plt.close()

# ============================================================================ E2
paper_df, num, cat = paper_clean(raw)
y_paper = paper_df[TARGET]
rules = {
    "Majority class (always 'repaid')": np.zeros(len(paper_df), dtype=int),
    "Rule: credit_type == EQUI": (paper_df.credit_type == "EQUI").astype(int).values,
}
e2 = []
for name, pred in rules.items():
    e2.append(dict(Method=name, Accuracy=accuracy_score(y_paper, pred),
                   Precision=precision_score(y_paper, pred, zero_division=0),
                   Recall=recall_score(y_paper, pred), F1=f1_score(y_paper, pred)))
e2 = pd.DataFrame(e2)
e2.to_csv(OUT / "E2_shortcut_baselines.csv", index=False)
print("\nE2 shortcut baselines on the paper-cleaned data:\n", e2.round(4).to_string(index=False))
summary["E2"] = e2.round(4).to_dict("records")
summary["paper_clean_rows"] = len(paper_df)
summary["paper_clean_equi_share"] = float((paper_df.credit_type == "EQUI").mean())

# ============================================================================ E3
def paper_models():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000), True),
        "KNN": (KNeighborsClassifier(n_neighbors=5, n_jobs=-1), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=10, random_state=SEED), False),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1), False),
        "XGBoost": (XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                  eval_metric="logloss", random_state=SEED, n_jobs=-1), False),
    }


def paper_protocol(df_raw, label):
    df, num_, cat_ = paper_clean(df_raw)
    enc = label_encode(df, cat_)
    X, y = enc.drop(columns=[TARGET]), enc[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    rows = []
    for name, (model, scaled) in paper_models().items():
        a, b = (scaler.transform(Xtr), scaler.transform(Xte)) if scaled else (Xtr, Xte)
        model.fit(a, ytr)
        prob = model.predict_proba(b)[:, 1]
        m = metrics(yte, (prob >= 0.5).astype(int), prob)
        rows.append(dict(Setting=label, Model=name, Rows=len(df), DefaultRate=float(y.mean()), **m))
        print(f"  {label:22s} {name:20s} acc {m['Accuracy']:.4f} rec {m['Recall']:.3f} "
              f"f1 {m['F1']:.3f} auc {m['AUC']:.3f}")
    return rows

print("\nE3 honest benchmark (paper protocol, with vs without artefact rows)")
e3 = pd.DataFrame(paper_protocol(raw, "Paper data (leaky)") +
                  paper_protocol(raw[~art], "Leakage-free (ours)"))
e3.to_csv(OUT / "E3_honest_benchmark.csv", index=False)
summary["E3"] = e3.round(4).to_dict("records")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
order = ["Logistic Regression", "KNN", "Decision Tree", "Random Forest", "XGBoost"]
xpos = np.arange(len(order))
for ax, metric in zip(axes, ["AUC", "Recall", "F1"]):
    for k, (setting, color) in enumerate([("Paper data (leaky)", GREY), ("Leakage-free (ours)", BLUE)]):
        vals = e3[e3.Setting == setting].set_index("Model").loc[order, metric]
        ax.bar(xpos + (k - 0.5) * 0.38, vals, 0.38, color=color, label=setting)
    ax.set_xticks(xpos, ["LR", "KNN", "DT", "RF", "XGB"])
    ax.set_title(metric); ax.set_ylim(0, 1)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("E3. Same five models: reported (leaky) vs honest (leakage-free) performance", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "E3_honest_benchmark.png", dpi=160); plt.close()

# ============================================================================ E4
# Leakage-aware protocol (also used for the deployed model):
#  * artefact rows removed, paper's leaky columns dropped, credit_type dropped (a bureau name
#    is not a borrower attribute and carries no signal once the artefact is removed)
#  * NO outlier removal on the test set, imputation statistics learned on TRAIN only
#  * 60/20/20 stratified train / validation / test split; thresholds chosen on VALIDATION only
clean = raw[~art].drop(columns=PAPER_DROP + ["credit_type"]).reset_index(drop=True)
num_c = clean.drop(columns=[TARGET]).select_dtypes(include="number").columns.tolist()
cat_c = [c for c in clean.columns if c not in num_c + [TARGET]]


def best_threshold(y, prob):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [((prob < t) & (y == 1)).sum() * COST_FN + ((prob >= t) & (y == 0)).sum() * COST_FP
             for t in grid]
    return float(grid[int(np.argmin(costs))])


def xgb(spw=1.0, seed=SEED):
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, eval_metric="logloss",
                         random_state=seed, n_jobs=-1, scale_pos_weight=spw)


print("\nE4 cost-sensitive learning on the leakage-free data (5 seeds)")
e4_rows, thresholds = [], []
for seed in range(42, 47):
    tr, te = train_test_split(clean, test_size=0.2, random_state=seed, stratify=clean[TARGET])
    tr, va = train_test_split(tr, test_size=0.25, random_state=seed, stratify=tr[TARGET])
    enc = TabularEncoder(num_c, cat_c).fit(records(tr, num_c + cat_c))
    Xtr, Xva, Xte = (enc.transform(records(d, num_c + cat_c)) for d in (tr, va, te))
    ytr, yva, yte = tr[TARGET].values, va[TARGET].values, te[TARGET].values
    spw = (ytr == 0).sum() / (ytr == 1).sum()

    base = xgb(seed=seed).fit(Xtr, ytr)
    weighted = xgb(spw, seed).fit(Xtr, ytr)
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    smote = xgb(seed=seed).fit(Xs, ys)
    t_base = best_threshold(yva, base.predict_proba(Xva)[:, 1])
    t_w = best_threshold(yva, weighted.predict_proba(Xva)[:, 1])
    thresholds.append((t_base, t_w))
    variants = {
        "A. Baseline XGBoost (t=0.50)": (base, 0.5),
        "B. Class weighting (t=0.50)": (weighted, 0.5),
        "C. SMOTE oversampling (t=0.50)": (smote, 0.5),
        "D. Cost-tuned threshold": (base, t_base),
        "E. Class weighting + cost-tuned threshold": (weighted, t_w),
    }
    for name, (model, t) in variants.items():
        prob = model.predict_proba(Xte)[:, 1]
        e4_rows.append(dict(Seed=seed, Method=name, Threshold=t,
                            **metrics(yte, (prob >= t).astype(int), prob)))
    print(f"  seed {seed}: thresholds base={t_base} weighted={t_w}  ({time.time()-t0:.0f}s)")

e4 = pd.DataFrame(e4_rows)
e4.to_csv(OUT / "E4_cost_sensitive_all_seeds.csv", index=False)
cols = ["Threshold", "Accuracy", "Precision", "Recall", "F1", "F2", "BalancedAcc", "AUC", "PR_AUC", "FN", "FP", "Cost"]
e4_mean = e4.groupby("Method")[cols].mean()
e4_std = e4.groupby("Method")[cols].std()
e4_table = e4_mean.round(4).astype(str) + " ± " + e4_std.round(4).astype(str)
e4_mean.to_csv(OUT / "E4_cost_sensitive_mean.csv")
e4_std.to_csv(OUT / "E4_cost_sensitive_std.csv")
print(e4_mean.round(3).to_string())
summary["E4_mean"] = e4_mean.round(4).reset_index().to_dict("records")
summary["E4_std"] = e4_std.round(4).reset_index().to_dict("records")
summary["E4_test_rows"] = len(te)
summary["E4_clean_rows"] = len(clean)
summary["E4_clean_default_rate"] = float(clean[TARGET].mean())

# cost-ratio sensitivity on the last seed (validation-chosen thresholds, test-set results)
sens = []
pv, pt = base.predict_proba(Xva)[:, 1], base.predict_proba(Xte)[:, 1]
for ratio in [1, 2, 3, 5, 10]:
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [((pv < t) & (yva == 1)).sum() * ratio + ((pv >= t) & (yva == 0)).sum() for t in grid]
    t = float(grid[int(np.argmin(costs))])
    pred = (pt >= t).astype(int)
    sens.append(dict(CostRatio_FN_to_FP=ratio, Threshold=t, Recall=recall_score(yte, pred),
                     Precision=precision_score(yte, pred), F1=f1_score(yte, pred)))
sens = pd.DataFrame(sens)
sens.to_csv(OUT / "E4_cost_ratio_sensitivity.csv", index=False)
summary["E4_sensitivity"] = sens.round(4).to_dict("records")
print("\nCost-ratio sensitivity:\n", sens.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
names = list(e4_mean.index)
short = ["A Base", "B Weights", "C SMOTE", "D Threshold", "E W+T"]
x = np.arange(len(names))
axes[0].bar(x - 0.2, e4_mean.Recall, 0.4, yerr=e4_std.Recall, color=BLUE, label="Recall (defaulters caught)")
axes[0].bar(x + 0.2, e4_mean.Precision, 0.4, yerr=e4_std.Precision, color=ORANGE, label="Precision")
axes[0].set_xticks(x, short); axes[0].set_ylim(0, 1); axes[0].legend(fontsize=8)
axes[0].set_title("Recall vs precision (mean ± sd, 5 seeds)")
axes[1].bar(x, e4_mean.Cost, yerr=e4_std.Cost, color=[GREY, BLUE, BLUE, GREEN, GREEN])
axes[1].set_xticks(x, short); axes[1].set_title(f"Expected cost (FN×{COST_FN} + FP×{COST_FP}), lower is better")
fig.suptitle("E4. Cost-sensitive learning on the leakage-free data", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "E4_cost_sensitive.png", dpi=160); plt.close()

# ============================================================================ E5
print("\nE5 explainability (TreeSHAP via XGBoost pred_contribs)")
def shap_importance(train_df, test_df, num_, cat_, label):
    enc = TabularEncoder(num_, cat_).fit(records(train_df, num_ + cat_))
    model = xgb().fit(enc.transform(records(train_df, num_ + cat_)), train_df[TARGET].values)
    X = enc.transform(records(test_df.head(3000), num_ + cat_))
    contribs = model.get_booster().predict(DMatrix(X), pred_contribs=True)
    agg = pd.DataFrame([aggregate_contributions(c, enc.groups) for c in contribs])
    imp = agg.abs().mean().sort_values(ascending=False)
    imp.to_csv(OUT / f"E5_shap_{label}.csv", header=["mean_abs_shap"])
    return imp

leaky_df = raw.drop(columns=PAPER_DROP)
num_l = leaky_df.drop(columns=[TARGET]).select_dtypes(include="number").columns.tolist()
cat_l = [c for c in leaky_df.columns if c not in num_l + [TARGET]]
ltr, lte = train_test_split(leaky_df, test_size=0.2, random_state=SEED, stratify=leaky_df[TARGET])
imp_leaky = shap_importance(ltr, lte, num_l, cat_l, "paper_data_leaky")
ctr, cte = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean[TARGET])
imp_clean = shap_importance(ctr, cte, num_c, cat_c, "leakage_aware")
print(" leaky top-5:", imp_leaky.head(5).round(3).to_dict())
print(" clean top-5:", imp_clean.head(5).round(3).to_dict())
summary["E5_leaky_top"] = imp_leaky.head(8).round(4).to_dict()
summary["E5_clean_top"] = imp_clean.head(8).round(4).to_dict()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, imp, title, color in [(axes[0], imp_leaky, "Model on paper data (leaky)", GREY),
                              (axes[1], imp_clean, "Leakage-aware model (ours)", BLUE)]:
    top = imp.head(10)[::-1]
    ax.barh(top.index, top.values, color=[RED if i == "credit_type" else color for i in top.index])
    ax.set_title(title); ax.set_xlabel("mean |SHAP| (log-odds)")
fig.suptitle("E5. What the model relies on: the leaky model is dominated by the bureau artefact", fontsize=11)
plt.tight_layout(); plt.savefig(OUT / "E5_shap_importance.png", dpi=160); plt.close()

(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"\nDone in {time.time()-t0:.0f}s. Results in docs/novelty/")
