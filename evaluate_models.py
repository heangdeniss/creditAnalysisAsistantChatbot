"""
evaluate_models.py  —  Comprehensive model evaluation & visualisation
                        for the Credit-Risk RAG project.

What it does
------------
1.  Loads all four trained models (Logistic Regression, CatBoost,
    Neural Network, Random Forest).
2.  Generates a synthetic test set that matches the training feature
    schema (15 features, same column order as FEATURE_COLS).
3.  Produces the following diagnostic plots:

    ┌─────────────────────────────────────────────────────────────────┐
    │  Plot 1 – ROC Curves (all 4 models on one axes)                 │
    │  Plot 2 – Precision-Recall Curves (all 4 models)                │
    │  Plot 3 – Confusion Matrix (2×2 grid, one per model)            │
    │  Plot 4 – Probability Distribution (predicted PD histogram)     │
    │  Plot 5 – Calibration Curves (reliability diagrams)             │
    │  Plot 6 – Feature Importance / SHAP summary (horizontal bar)    │
    │  Plot 7 – Model Performance Radar Chart (AUC, F1, Prec, Rec)    │
    │  Plot 8 – Expected-Loss Sensitivity (PD% vs EL for loan sizes)  │
    │  Plot 9 – Risk-Grade Distribution (A–E bar chart per model)     │
    │  Plot 10 – RAG Eval Summary (if eval report exists)             │
    └─────────────────────────────────────────────────────────────────┘

Usage
-----
    python evaluate_models.py                      # saves 9 PNGs to ./eval_plots/<timestamp>/
    python evaluate_models.py --n 2000             # more test samples
    python evaluate_models.py --out-dir my_folder  # custom output folder
    python evaluate_models.py --rag-report PATH    # also plot RAG eval data
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # non-interactive: renders to file, no popup windows
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({
    "figure.facecolor":  "#0f0f1a",
    "axes.facecolor":    "#161626",
    "axes.edgecolor":    "#2a2a4a",
    "axes.labelcolor":   "#c0c0e0",
    "xtick.color":       "#8888aa",
    "ytick.color":       "#8888aa",
    "text.color":        "#e0e0f0",
    "grid.color":        "#2a2a4a",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "legend.facecolor":  "#1e1e32",
    "legend.edgecolor":  "#3a3a5a",
    "font.family":       "DejaVu Sans",
})

# ─────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────
_ROOT   = Path(__file__).resolve().parent
_MLDIR  = _ROOT / "ML_Model"
_BACKEND = _ROOT / "BACKEND"
sys.path.insert(0, str(_BACKEND))

MODEL_PATHS = {
    "Logistic\nRegression": _MLDIR / "Logistic regression model.joblib",
    "CatBoost":             _MLDIR / "catboost_model_complete.pkl",
    "Neural\nNetwork":      _MLDIR / "nn_model.pkl",
    "Random\nForest":       _MLDIR / "random_forest_model.pkl",
}

# Short names for legends
MODEL_SHORT = {
    "Logistic\nRegression": "LogReg",
    "CatBoost":             "CatBoost",
    "Neural\nNetwork":      "NeuralNet",
    "Random\nForest":       "RandomForest",
}

FEATURE_COLS = [
    "person_age", "person_income", "person_emp_length",
    "loan_amnt", "loan_int_rate", "cb_person_cred_hist_length",
    "person_home_ownership_OTHER", "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION", "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL", "loan_intent_PERSONAL", "loan_intent_VENTURE",
    "cb_person_default_on_file_Y",
]

FEATURE_LABELS = {
    "person_age":                  "Age",
    "person_income":               "Annual Income",
    "person_emp_length":           "Employment Length",
    "loan_amnt":                   "Loan Amount",
    "loan_int_rate":               "Interest Rate",
    "cb_person_cred_hist_length":  "Credit History Length",
    "person_home_ownership_OTHER": "Home: Other",
    "person_home_ownership_OWN":   "Home: Own",
    "person_home_ownership_RENT":  "Home: Rent",
    "loan_intent_EDUCATION":       "Purpose: Education",
    "loan_intent_HOMEIMPROVEMENT": "Purpose: Home Impr.",
    "loan_intent_MEDICAL":         "Purpose: Medical",
    "loan_intent_PERSONAL":        "Purpose: Personal",
    "loan_intent_VENTURE":         "Purpose: Venture",
    "cb_person_default_on_file_Y": "Prior Default",
}

# Vibrant palette per model
PALETTE = {
    "Logistic\nRegression": "#4fc3f7",   # sky blue
    "CatBoost":             "#f48fb1",   # pink
    "Neural\nNetwork":      "#a5d6a7",   # mint
    "Random\nForest":       "#ffcc80",   # amber
}

GRADE_COLORS = ["#4ade80", "#a3e635", "#facc15", "#fb923c", "#f87171"]


# ─────────────────────────────────────────────────────────
# Synthetic test-set generator
# ─────────────────────────────────────────────────────────
rng = np.random.default_rng(42)


def _make_test_data(n: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic test set that mirrors the real data distribution
    used to train the credit-risk models.

    Returns
    -------
    X : (n, 15) float64 array in FEATURE_COLS order
    y : (n,)    binary labels  (1 = default)
    """
    age       = rng.integers(20, 76, n).astype(float)
    income    = rng.exponential(55_000, n).clip(5_000, 300_000)
    emp_len   = rng.integers(0, 25, n).astype(float)
    loan_amnt = rng.uniform(500, 35_000, n)
    int_rate  = rng.uniform(5.0, 28.0, n)
    cred_hist = rng.integers(1, 30, n).astype(float)

    # one-hot home ownership  (MORTGAGE baseline)
    home_idx = rng.choice([0, 1, 2, 3], n, p=[0.45, 0.15, 0.20, 0.20])
    home_OTHER = (home_idx == 1).astype(float)
    home_OWN   = (home_idx == 2).astype(float)
    home_RENT  = (home_idx == 3).astype(float)

    # one-hot loan intent  (DEBTCONSOLIDATION baseline)
    intent_idx = rng.choice(range(6), n, p=[0.30, 0.15, 0.15, 0.15, 0.10, 0.15])
    intent_EDU  = (intent_idx == 1).astype(float)
    intent_HOME = (intent_idx == 2).astype(float)
    intent_MED  = (intent_idx == 3).astype(float)
    intent_PERS = (intent_idx == 4).astype(float)
    intent_VENT = (intent_idx == 5).astype(float)

    cb_default = rng.binomial(1, 0.18, n).astype(float)

    # Synthetic label: higher risk for high int rate, high LTI, prior default
    lti       = loan_amnt / income.clip(1)
    log_odds  = (
        -3.5
        + 0.12  * (int_rate - 12)
        + 2.0   * lti
        + 1.2   * cb_default
        - 0.04  * (income / 10_000)
        + 0.3   * home_RENT
        + rng.normal(0, 0.5, n)
    )
    prob_y = 1 / (1 + np.exp(-log_odds))
    y = rng.binomial(1, prob_y).astype(int)

    X = np.column_stack([
        age, income, emp_len, loan_amnt, int_rate, cred_hist,
        home_OTHER, home_OWN, home_RENT,
        intent_EDU, intent_HOME, intent_MED, intent_PERS, intent_VENT,
        cb_default,
    ]).astype(np.float64)

    return X, y


# ─────────────────────────────────────────────────────────
# Model loaders & inference wrappers
# ─────────────────────────────────────────────────────────

def _load_any(path: Path):
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        try:
            with path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            return None


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _nn_forward(x_scaled: np.ndarray, params: dict) -> float:
    L = len(params) // 2
    a = x_scaled.copy()
    for l in range(1, L + 1):
        W = params[f"W{l}"]
        b = params[f"b{l}"].flatten()
        z = W @ a + b
        if l < L:
            a = np.maximum(0.0, z)
        else:
            return float(z[0])
    return 0.0


def _proba_lr(pkg, X: np.ndarray) -> np.ndarray:
    mean  = np.asarray(pkg["mean"])
    std   = np.asarray(pkg["std"]).clip(1e-9)
    beta  = np.asarray(pkg["beta"]).flatten()
    Xs    = (X - mean) / std
    bias  = np.ones((len(Xs), 1))
    logit = np.c_[bias, Xs] @ beta
    return _sigmoid(logit)


def _proba_cb(pkg, X: np.ndarray) -> np.ndarray:
    scaler = pkg["scaler"]
    model  = pkg["model"]
    bias   = np.ones((len(X), 1))
    Xs     = np.c_[bias, scaler.transform(X)]
    return model.predict_proba(Xs)[:, 1]


def _proba_nn(pkg, X: np.ndarray) -> np.ndarray:
    scaler = pkg["scaler"]
    params = pkg["nn_params"]
    Xs     = scaler.transform(X)
    return np.array([_sigmoid(_nn_forward(row, params)) for row in Xs])


def _proba_rf(pkg, X: np.ndarray) -> np.ndarray:
    if isinstance(pkg, dict):
        model = pkg["model"]
        if "scaler" in pkg:
            bias = np.ones((len(X), 1))
            X    = np.c_[bias, pkg["scaler"].transform(X)]
    else:
        model = pkg
    n_feat = int(getattr(model, "n_features_in_", X.shape[1]))
    if n_feat == X.shape[1] + 1:
        X = np.c_[np.ones((len(X), 1)), X]
    return model.predict_proba(X)[:, 1]


_PROBA_FN = {
    "Logistic\nRegression": _proba_lr,
    "CatBoost":             _proba_cb,
    "Neural\nNetwork":      _proba_nn,
    "Random\nForest":       _proba_rf,
}


def collect_probas(X: np.ndarray) -> dict[str, np.ndarray | None]:
    results: dict[str, np.ndarray | None] = {}
    for name, path in MODEL_PATHS.items():
        pkg = _load_any(path)
        if pkg is None:
            print(f"  [SKIP] {name} — model file not found at {path}")
            results[name] = None
            continue
        try:
            proba = _PROBA_FN[name](pkg, X)
            results[name] = proba
            print(f"  [OK]   {name} — min={proba.min():.3f}  max={proba.max():.3f}  mean={proba.mean():.3f}")
        except Exception as exc:
            print(f"  [ERR]  {name} — {exc}")
            results[name] = None
    return results


# ─────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────

def _roc(y_true, proba):
    thresholds = np.linspace(0, 1, 200)
    tpr_list, fpr_list = [], []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        tn = np.sum((pred == 0) & (y_true == 0))
        tpr_list.append(tp / max(tp + fn, 1))
        fpr_list.append(fp / max(fp + tn, 1))
    fpr  = np.array(fpr_list)
    tpr  = np.array(tpr_list)
    auc  = float(-np.trapz(tpr, fpr))
    return fpr, tpr, auc


def _prc(y_true, proba):
    thresholds = np.linspace(0, 1, 200)
    prec_list, rec_list = [], []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        p  = tp / max(tp + fp, 1)
        r  = tp / max(tp + fn, 1)
        prec_list.append(p)
        rec_list.append(r)
    prec = np.array(prec_list)
    rec  = np.array(rec_list)
    ap   = float(-np.trapz(prec, rec))
    return prec, rec, ap


def _best_threshold(y_true, proba):
    """Return threshold that maximises F1."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 100):
        pred = (proba >= t).astype(int)
        tp   = np.sum((pred == 1) & (y_true == 1))
        fp   = np.sum((pred == 1) & (y_true == 0))
        fn   = np.sum((pred == 0) & (y_true == 1))
        f1   = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


def _confusion(y_true, pred):
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    return np.array([[tn, fp], [fn, tp]])


def _calibration_curve(y_true, proba, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    mean_pred, frac_pos = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (proba >= lo) & (proba < hi)
        if mask.sum() == 0:
            continue
        mean_pred.append(proba[mask].mean())
        frac_pos.append(y_true[mask].mean())
    return np.array(mean_pred), np.array(frac_pos)


def _risk_grade(pd_pct: float) -> str:
    if pd_pct <= 2:   return "A"
    if pd_pct <= 5:   return "B"
    if pd_pct <= 7:   return "C"
    if pd_pct <= 10:  return "D"
    return "E"


def _grade_dist(proba) -> dict[str, int]:
    d = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
    for p in proba:
        d[_risk_grade(p * 100)] += 1
    return d


def _feature_importances(X: np.ndarray, y: np.ndarray, probas: dict) -> dict[str, np.ndarray]:
    """Permutation-importance proxy: correlation of |feature - feature.mean()| with default."""
    imps = {}
    for name, proba in probas.items():
        if proba is None:
            continue
        corrs = np.array([abs(np.corrcoef(X[:, i], proba)[0, 1]) for i in range(X.shape[1])])
        imps[name] = corrs
    return imps


# ─────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────

def _ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_title(title, color="#e0e0f0", fontsize=11, pad=8, fontweight="bold")
    ax.set_xlabel(xlabel, color="#8888aa", fontsize=9)
    ax.set_ylabel(ylabel, color="#8888aa", fontsize=9)
    ax.grid(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")


def _tight():
    plt.tight_layout(pad=1.6)


# ─────────────────────────────────────────────────────────
# Main plotting routine
# ─────────────────────────────────────────────────────────

def make_all_plots(
    X: np.ndarray,
    y: np.ndarray,
    probas: dict[str, np.ndarray | None],
    *,
    rag_report: dict | None = None,
    out_dir: Path = Path("eval_plots"),
) -> None:

    active = {k: v for k, v in probas.items() if v is not None}
    if not active:
        print("No models available — nothing to plot.")
        return

    # Always create the output folder
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Saving plots to: {out_dir.resolve()}")

    # Pre-compute metrics
    metrics: dict[str, dict] = {}
    for name, proba in active.items():
        fpr, tpr, auc_v   = _roc(y, proba)
        prec, rec, ap_v   = _prc(y, proba)
        thresh, f1_v       = _best_threshold(y, proba)
        pred               = (proba >= thresh).astype(int)
        tp = np.sum((pred == 1) & (y == 1))
        fp = np.sum((pred == 1) & (y == 0))
        fn = np.sum((pred == 0) & (y == 1))
        tn = np.sum((pred == 0) & (y == 0))
        prec_v = tp / max(tp + fp, 1)
        rec_v  = tp / max(tp + fn, 1)
        cm     = _confusion(y, pred)
        mp, fp2 = _calibration_curve(y, proba)
        gd     = _grade_dist(proba)
        metrics[name] = {
            "fpr": fpr, "tpr": tpr, "auc": auc_v,
            "prec_curve": prec, "rec_curve": rec, "ap": ap_v,
            "thresh": thresh, "f1": f1_v,
            "precision": prec_v, "recall": rec_v,
            "cm": cm, "cal_pred": mp, "cal_true": fp2,
            "grade_dist": gd,
        }

    imps = _feature_importances(X, y, active)

    # ── Plot 1: ROC Curves ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="#555577", lw=1.2)
    for name, m in metrics.items():
        ax.plot(m["fpr"], m["tpr"],
                label=f"{MODEL_SHORT[name]}  AUC={m['auc']:.3f}",
                color=PALETTE[name], lw=2.2)
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="#aaaacc")
    _ax_style(ax, "ROC Curves — All Models", "False Positive Rate", "True Positive Rate")
    ax.legend(fontsize=9)
    _tight()
    fig.savefig(out_dir / "01_roc_curves.png", dpi=130, bbox_inches="tight")
    print("  [1/9] 01_roc_curves.png")
    plt.close(fig)

    # ── Plot 2: Precision-Recall Curves ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    base_rate = y.mean()
    ax.axhline(base_rate, ls="--", color="#555577", lw=1.2, label=f"Baseline (prevalence={base_rate:.2f})")
    for name, m in metrics.items():
        ax.plot(m["rec_curve"], m["prec_curve"],
                label=f"{MODEL_SHORT[name]}  AP={m['ap']:.3f}",
                color=PALETTE[name], lw=2.2)
    _ax_style(ax, "Precision-Recall Curves", "Recall", "Precision")
    ax.legend(fontsize=9)
    _tight()
    fig.savefig(out_dir / "02_precision_recall.png", dpi=130, bbox_inches="tight")
    print("  [2/9] 02_precision_recall.png")
    plt.close(fig)

    # ── Plot 3: Confusion Matrices ────────────────────────────────────────────
    n_models = len(metrics)
    fig, axes = plt.subplots(1, n_models, figsize=(3.5 * n_models, 3.8))
    if n_models == 1:
        axes = [axes]
    cmap = LinearSegmentedColormap.from_list("credit", ["#161626", "#4fc3f7"])
    for ax, (name, m) in zip(axes, metrics.items()):
        cm = m["cm"]
        im = ax.imshow(cm, cmap=cmap, aspect="auto")
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val < cm.max() * 0.6 else "#0f0f1a",
                        fontsize=13, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred No\nDefault", "Pred\nDefault"], fontsize=8)
        ax.set_yticklabels(["Actual No\nDefault", "Actual\nDefault"], fontsize=8)
        _ax_style(ax, MODEL_SHORT[name])
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        ax.set_xlabel(f"F1={m['f1']:.3f}  Acc={acc:.3f}", color="#8888aa", fontsize=8)
    fig.suptitle("Confusion Matrices  (threshold = best F1)", color="#e0e0f0", fontsize=12, fontweight="bold")
    _tight()
    fig.savefig(out_dir / "03_confusion_matrices.png", dpi=130, bbox_inches="tight")
    print("  [3/9] 03_confusion_matrices.png")
    plt.close(fig)

    # ── Plot 4: Predicted PD Distribution ────────────────────────────────────
    fig, axes = plt.subplots(1, n_models, figsize=(3.5 * n_models, 3.8), sharey=True)
    if n_models == 1:
        axes = [axes]
    bins = np.linspace(0, 1, 30)
    for ax, (name, m) in zip(axes, metrics.items()):
        proba = active[name]
        ax.hist(proba[y == 0], bins=bins, alpha=0.7, color="#4fc3f7", label="No Default")
        ax.hist(proba[y == 1], bins=bins, alpha=0.7, color="#f48fb1", label="Default")
        ax.axvline(m["thresh"], color="#ffcc80", lw=1.5, ls="--",
                   label=f"Thresh={m['thresh']:.2f}")
        _ax_style(ax, MODEL_SHORT[name], "Predicted Probability", "Count")
        ax.legend(fontsize=7)
    fig.suptitle("Predicted Probability Distribution by True Label", color="#e0e0f0", fontsize=12, fontweight="bold")
    _tight()
    fig.savefig(out_dir / "04_pd_distribution.png", dpi=130, bbox_inches="tight")
    print("  [4/9] 04_pd_distribution.png")
    plt.close(fig)

    # ── Plot 5: Calibration Curves ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="#555577", lw=1.5, label="Perfect calibration")
    for name, m in metrics.items():
        if len(m["cal_pred"]) > 1:
            ax.plot(m["cal_pred"], m["cal_true"],
                    "o-", color=PALETTE[name],
                    label=MODEL_SHORT[name], lw=2, markersize=5)
    _ax_style(ax, "Calibration Curves (Reliability Diagram)",
              "Mean Predicted Probability", "Fraction of Positives")
    ax.legend(fontsize=9)
    _tight()
    fig.savefig(out_dir / "05_calibration.png", dpi=130, bbox_inches="tight")
    print("  [5/9] 05_calibration.png")
    plt.close(fig)

    # ── Plot 6: Feature Importance ────────────────────────────────────────────
    feat_labels = [FEATURE_LABELS.get(c, c) for c in FEATURE_COLS]
    n_imp = len(imps)
    fig, axes = plt.subplots(1, n_imp, figsize=(4.5 * n_imp, 6), sharey=True)
    if n_imp == 1:
        axes = [axes]
    for ax, (name, imp) in zip(axes, imps.items()):
        order = np.argsort(imp)
        y_pos = np.arange(len(imp))
        bars  = ax.barh(y_pos, imp[order], color=PALETTE[name], alpha=0.85, edgecolor="#0f0f1a")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feat_labels[i] for i in order], fontsize=8)
        _ax_style(ax, MODEL_SHORT[name], "|Corr| w/ PD")
        # Gradient colour
        for i, bar in enumerate(bars):
            bar.set_alpha(0.4 + 0.6 * (i / len(bars)))
    fig.suptitle("Feature Importance  (|Correlation| with Predicted Default Probability)",
                 color="#e0e0f0", fontsize=12, fontweight="bold")
    _tight()
    fig.savefig(out_dir / "06_feature_importance.png", dpi=130, bbox_inches="tight")
    print("  [6/9] 06_feature_importance.png")
    plt.close(fig)

    # ── Plot 7: Radar / Spider Chart ──────────────────────────────────────────
    radar_metrics = ["AUC-ROC", "Avg Precision", "F1", "Precision", "Recall"]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    angles = np.linspace(0, 2 * math.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]  # close the polygon
    ax.set_facecolor("#161626")
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_metrics, color="#c0c0e0", fontsize=9)
    ax.set_rlabel_position(30)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color="#666680", fontsize=7)
    ax.grid(color="#2a2a4a", linestyle="--")
    ax.spines["polar"].set_color("#2a2a4a")

    handles = []
    for name, m in metrics.items():
        vals = [m["auc"], m["ap"], m["f1"], m["precision"], m["recall"]]
        vals += vals[:1]
        color = PALETTE[name]
        ax.plot(angles, vals, lw=2, color=color)
        ax.fill(angles, vals, alpha=0.18, color=color)
        handles.append(mpatches.Patch(color=color, label=MODEL_SHORT[name]))

    ax.set_title("Model Performance Radar", color="#e0e0f0", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    _tight()
    fig.savefig(out_dir / "07_radar_chart.png", dpi=130, bbox_inches="tight")
    print("  [7/9] 07_radar_chart.png")
    plt.close(fig)

    # ── Plot 8: Expected Loss Sensitivity ─────────────────────────────────────
    loan_sizes  = [5_000, 15_000, 25_000, 50_000]
    pd_range    = np.linspace(0, 30, 200)   # PD in %
    LGD         = 0.45
    fig, ax = plt.subplots(figsize=(8, 5))
    ls_styles   = ["-", "--", "-.", ":"]
    el_colors   = ["#4fc3f7", "#a5d6a7", "#ffcc80", "#f48fb1"]
    for loan, ls, color in zip(loan_sizes, ls_styles, el_colors):
        el = (pd_range / 100) * loan * LGD
        ax.plot(pd_range, el, lw=2.2, ls=ls, color=color, label=f"Loan = ${loan:,}")

    # Overlay model-specific mean PD
    for name, proba in active.items():
        mean_pd = float(proba.mean() * 100)
        ax.axvline(mean_pd, color=PALETTE[name], lw=1.5, alpha=0.55,
                   label=f"{MODEL_SHORT[name]} μ-PD={mean_pd:.1f}%")

    _ax_style(ax, "Expected Loss Sensitivity  (EL = PD × LGD × EAD, LGD=45%)",
              "Probability of Default (%)", "Expected Loss ($)")
    ax.legend(fontsize=8, ncol=2)
    _tight()
    fig.savefig(out_dir / "08_expected_loss.png", dpi=130, bbox_inches="tight")
    print("  [8/9] 08_expected_loss.png")
    plt.close(fig)

    # ── Plot 9: Risk Grade Distribution ──────────────────────────────────────
    grades = ["A", "B", "C", "D", "E"]
    x_pos  = np.arange(len(grades))
    width  = 0.8 / max(n_models, 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    offsets = np.linspace(-0.4 + width / 2, 0.4 - width / 2, n_models)
    for offset, (name, m) in zip(offsets, metrics.items()):
        counts = [m["grade_dist"][g] for g in grades]
        bars = ax.bar(x_pos + offset, counts, width=width * 0.92,
                      color=PALETTE[name], alpha=0.85, label=MODEL_SHORT[name],
                      edgecolor="#0f0f1a")
        for bar, cnt in zip(bars, counts):
            if cnt > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                        str(cnt), ha="center", va="bottom", fontsize=7.5,
                        color="#c0c0e0")

    # Grade legend
    grade_labels = ["A ≤2%", "B ≤5%", "C ≤7%", "D ≤10%", "E >10%"]
    for i, (g, gl, gc) in enumerate(zip(grades, grade_labels, GRADE_COLORS)):
        ax.bar(x_pos[i], 0, color=gc, alpha=0.3)   # invisible — just for colour strip
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [f"{g}\n{gl}" for g, gl in zip(grades, ["≤2% PD", "≤5% PD", "≤7% PD", "≤10% PD", ">10% PD"])],
        fontsize=9,
    )
    _ax_style(ax, "Risk Grade Distribution (A = Best, E = Worst)", "Risk Grade", "Count")
    ax.legend(fontsize=9)
    _tight()
    fig.savefig(out_dir / "09_risk_grades.png", dpi=130, bbox_inches="tight")
    print("  [9/9] 09_risk_grades.png")
    plt.close(fig)

    # ── Plot 10: RAG Eval Summary ─────────────────────────────────────────────
    if rag_report and "summary" in rag_report:
        s = rag_report["summary"]
        rag_kv = {
            "Pass Rate":           s.get("pass_rate", 0),
            "Avg Relevance":       s.get("avg_relevance", 0),
            "Avg Grounding":       s.get("avg_grounding", 0),
            "Retrieval Hit Rate":  s.get("retrieval_hit_rate", 0),
            "Avg KW Recall":       s.get("avg_keyword_recall", 0),
            "Abstention Accuracy": s.get("abstention_accuracy", 0),
        }
        rag_labels = list(rag_kv.keys())
        rag_vals   = list(rag_kv.values())

        fig, (ax_bar, ax_lat) = plt.subplots(1, 2, figsize=(12, 5),
                                              gridspec_kw={"width_ratios": [2, 1]})

        # Bar chart
        colors_rag = ["#4ade80" if v >= 0.8 else "#facc15" if v >= 0.6 else "#f87171"
                      for v in rag_vals]
        bars = ax_bar.barh(rag_labels, rag_vals, color=colors_rag, alpha=0.85, edgecolor="#0f0f1a")
        ax_bar.axvline(0.8, color="#4ade80", lw=1.5, ls="--", alpha=0.6, label="Target (0.80)")
        for bar, v in zip(bars, rag_vals):
            ax_bar.text(max(v + 0.01, 0.02), bar.get_y() + bar.get_height() / 2,
                        f"{v:.3f}", va="center", fontsize=9, color="#e0e0f0")
        ax_bar.set_xlim(0, 1.15)
        _ax_style(ax_bar, f"RAG Pipeline — Eval Summary  (n={s.get('cases', '?')} cases)",
                  "Score", "")
        ax_bar.legend(fontsize=9)

        # Latency
        lat = s.get("avg_latency_ms", 0)
        ax_lat.bar(["Avg Latency"], [lat], color="#f48fb1", alpha=0.85, edgecolor="#0f0f1a", width=0.4)
        ax_lat.text(0, lat + lat * 0.04, f"{lat:.0f} ms", ha="center", fontsize=10, color="#e0e0f0")
        _ax_style(ax_lat, "RAG Latency", "", "Milliseconds")

        _tight()
        fig.savefig(out_dir / "10_rag_eval.png", dpi=130, bbox_inches="tight")
        print("  [+]  10_rag_eval.png")
        plt.close(fig)
    else:
        print("  [INFO] No RAG report provided — skipping Plot 10.")
        print("         Run:  python BACKEND/eval/rag_eval.py --output rag_report.json")
        print("         Then: python evaluate_models.py --rag-report rag_report.json")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"{'Model':<18} {'AUC':>7} {'AP':>7} {'F1':>7} {'Prec':>7} {'Recall':>7}")
    print("-" * 62)
    for name, m in metrics.items():
        print(
            f"{MODEL_SHORT[name]:<18} "
            f"{m['auc']:>7.4f} "
            f"{m['ap']:>7.4f} "
            f"{m['f1']:>7.4f} "
            f"{m['precision']:>7.4f} "
            f"{m['recall']:>7.4f}"
        )
    print("=" * 62)
    print(f"\n  All plots saved to: {out_dir.resolve()}")


# ─────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Credit-risk model evaluation plots")
    ap.add_argument("--n",          type=int,  default=1000, help="Synthetic test-set size (default 1000)")
    ap.add_argument("--out-dir",    default="",              help="Output folder (default: eval_plots/<timestamp>)")
    ap.add_argument("--rag-report", default="",              help="Path to rag_eval JSON report")
    args = ap.parse_args()

    # Build a timestamped output folder if the user didn't specify one
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("eval_plots") / timestamp

    print(f"\n{'='*55}")
    print("  Credit-Risk Model Evaluation Dashboard")
    print(f"{'='*55}")
    print(f"  Test samples : {args.n}")
    print(f"  Output folder: {out_dir}")
    print(f"  Models dir   : {_MLDIR}")
    print(f"{'='*55}\n")

    print("[1/3] Generating synthetic test data...")
    X, y = _make_test_data(args.n)
    print(f"      X.shape={X.shape}  y.mean()={y.mean():.3f}  (default rate)")

    print("\n[2/3] Running inference on all models...")
    probas = collect_probas(X)

    rag_report = None
    if args.rag_report:
        try:
            with open(args.rag_report, "r", encoding="utf-8") as f:
                rag_report = json.load(f)
            print(f"\n      RAG report loaded from: {args.rag_report}")
        except Exception as exc:
            print(f"\n  [WARN] Could not load RAG report: {exc}")

    print("\n[3/3] Building plots...\n")
    make_all_plots(
        X, y, probas,
        rag_report=rag_report,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
