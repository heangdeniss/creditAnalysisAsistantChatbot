"""
evaluate_rag.py  --  RAG pipeline + LLM evaluation dashboard
                     for the Credit-Risk RAG (Llama 3.2 1B) project.

Two modes
---------
A)  LIVE  — runs rag_eval.py against the running backend and then plots.
    Requires the backend stack (ChromaDB + model) to be accessible.

        python evaluate_rag.py --live

B)  REPORT  — loads a pre-saved JSON report and plots immediately.
    Generate the report first:
        python BACKEND/eval/rag_eval.py --output rag_report.json

    Then plot:
        python evaluate_rag.py --report rag_report.json

Plots produced (saved as PNG to eval_rag/<timestamp>/)
------------------------------------------------------
  01_summary_radar.png       — overall metric radar chart
  02_per_case_scores.png     — relevance + grounding per question (bar)
  03_pass_fail_heatmap.png   — pass / fail breakdown heatmap
  04_keyword_recall.png      — keyword recall per case
  05_latency.png             — response latency histogram + per-case bars
  06_abstention.png          — should-abstain vs did-abstain matrix
  07_score_distributions.png — box plots of all metric distributions
  08_retrieval_hits.png      — retrieval hit rate per case
  09_retrieval_settings.png  — active RAG configuration panel
  10_ablation.png            — active vs broader retrieval (if --ablation run)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # save to file without popup windows
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

# ── Style ────────────────────────────────────────────────────────────────────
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

_ROOT    = Path(__file__).resolve().parent
_BACKEND = _ROOT / "BACKEND"
_EVAL_PY = _BACKEND / "eval" / "rag_eval.py"

# Colour constants
C_PASS    = "#4ade80"
C_FAIL    = "#f87171"
C_WARN    = "#facc15"
C_BLUE    = "#4fc3f7"
C_PINK    = "#f48fb1"
C_MINT    = "#a5d6a7"
C_AMBER   = "#ffcc80"
C_PURPLE  = "#c084fc"
C_DARK    = "#0f0f1a"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_title(title, color="#e0e0f0", fontsize=11, pad=8, fontweight="bold")
    ax.set_xlabel(xlabel, color="#8888aa", fontsize=9)
    ax.set_ylabel(ylabel, color="#8888aa", fontsize=9)
    ax.grid(True)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")


def _save(fig, path: Path, label: str):
    plt.tight_layout(pad=1.6)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  {label}  {path.name}")


def _score_color(v: float) -> str:
    if v >= 0.8: return C_PASS
    if v >= 0.6: return C_WARN
    return C_FAIL


# ── Live runner ───────────────────────────────────────────────────────────────

def run_live_eval(
    *,
    model: str = "llama-1b",
    retrieval_only: bool = False,
    ablation: bool = False,
    output_json: Path,
) -> dict:
    """Invoke the running backend's /eval/rag endpoint and return the parsed report."""
    import requests
    
    url = "http://localhost:8000/eval/rag"
    payload = {
        "model": model,
        "retrieval_only": retrieval_only,
        "ablation": ablation
    }
    
    print(f"\n  Requesting live evaluation from {url} ...")
    try:
        response = requests.post(url, json=payload, timeout=600)
        response.raise_for_status()
        report = response.json()
    except Exception as exc:
        raise RuntimeError(f"Failed to query backend {url}: {exc}\nMake sure `python app.py` is running in the BACKEND folder.") from exc
    
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        
    return report


# ── Plot functions ─────────────────────────────────────────────────────────────

def plot_summary_radar(summary: dict, out: Path):
    """Plot 01 — overall metric spider chart."""
    metrics = {
        "Pass Rate":      summary.get("pass_rate",          0),
        "Relevance":      summary.get("avg_relevance",      0),
        "Grounding":      summary.get("avg_grounding",      0),
        "Retrieval Hit":  summary.get("retrieval_hit_rate", 0),
        "KW Recall":      summary.get("avg_keyword_recall", 0),
        "Abstention Acc": summary.get("abstention_accuracy",0),
    }
    labels = list(metrics.keys())
    vals   = list(metrics.values())
    N      = len(labels)
    angles = np.linspace(0, 2 * math.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    vals   += vals[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    ax.set_facecolor("#161626")
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color="#c0c0e0", fontsize=9.5)
    ax.set_rlabel_position(30)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color="#555577", fontsize=7)
    ax.grid(color="#2a2a4a", linestyle="--")
    ax.spines["polar"].set_color("#2a2a4a")

    # Green zone (target >= 0.8)
    target_vals = [0.8] * N + [0.8]
    ax.fill(angles, target_vals, alpha=0.08, color=C_PASS)
    ax.plot(angles, target_vals, "--", color=C_PASS, lw=1, alpha=0.5)

    ax.plot(angles, vals, lw=2.5, color=C_BLUE)
    ax.fill(angles, vals, alpha=0.25, color=C_BLUE)

    # Annotate values
    for angle, val, label in zip(angles[:-1], vals[:-1], labels):
        ax.annotate(
            f"{val:.2f}",
            xy=(angle, val),
            xytext=(angle, min(val + 0.12, 1.1)),
            ha="center", va="center",
            color=_score_color(val), fontsize=8, fontweight="bold",
        )

    pass_rate = summary.get("pass_rate", 0)
    n_cases   = summary.get("cases", "?")
    ax.set_title(
        f"RAG + LLM — Overall Metrics\n"
        f"n={n_cases} cases  |  Pass Rate = {pass_rate:.1%}",
        color="#e0e0f0", fontsize=12, fontweight="bold", pad=22,
    )
    _save(fig, out, "[1/10]")


def plot_per_case_scores(cases: list[dict], out: Path):
    """Plot 02 — relevance & grounding per case (grouped horizontal bars)."""
    ids  = [c["id"][:22] for c in cases]
    rel  = [float(c.get("relevance_score",  0)) for c in cases]
    grnd = [float(c.get("grounding_score", 0)) for c in cases]
    passed = [c.get("passed", False) for c in cases]
    n    = len(ids)

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.55 + 1.5)))
    y_pos = np.arange(n)
    h     = 0.35

    bars_r = ax.barh(y_pos + h / 2, rel,  h, color=C_BLUE,  alpha=0.85, label="Relevance",  edgecolor=C_DARK)
    bars_g = ax.barh(y_pos - h / 2, grnd, h, color=C_MINT,  alpha=0.85, label="Grounding",  edgecolor=C_DARK)

    # Pass/fail marker
    for i, (r, g, p) in enumerate(zip(rel, grnd, passed)):
        marker_color = C_PASS if p else C_FAIL
        ax.scatter([1.03], [y_pos[i]], s=70, color=marker_color,
                   marker="*" if p else "x", zorder=5, clip_on=False)
        ax.text(max(r, 0.03) + 0.01, y_pos[i] + h / 2, f"{r:.2f}",
                va="center", fontsize=7.5, color="#e0e0f0")
        ax.text(max(g, 0.03) + 0.01, y_pos[i] - h / 2, f"{g:.2f}",
                va="center", fontsize=7.5, color="#e0e0f0")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ids, fontsize=8.5)
    ax.axvline(0.8, color=C_PASS, lw=1.5, ls="--", alpha=0.6, label="Target (0.80)")
    ax.set_xlim(0, 1.12)
    _ax_style(ax, "Per-Case Relevance & Grounding  (* = Pass, x = Fail)", "Score", "Case ID")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, out, "[2/10]")


def plot_pass_fail_heatmap(cases: list[dict], out: Path):
    """Plot 03 — multi-dimension pass/fail heatmap per case."""
    cols = ["passed", "retrieval_hit", "abstention_ok", "forbidden_hit"]
    col_labels = ["Passed", "Retrieval Hit", "Abstention OK", "Forbidden Phrase"]
    ids  = [c["id"][:22] for c in cases]
    n    = len(cases)

    data = np.zeros((n, len(cols)), dtype=float)
    for i, case in enumerate(cases):
        for j, col in enumerate(cols):
            val = bool(case.get(col, False))
            # For forbidden_hit, red = True (bad), green = False
            data[i, j] = 1.0 if (val ^ (col == "forbidden_hit")) else 0.0

    cmap = LinearSegmentedColormap.from_list("pf", [C_FAIL, "#2a2a4a", C_PASS])
    fig, ax = plt.subplots(figsize=(8, max(4, n * 0.5 + 1.5)))
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9, rotation=15, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(ids, fontsize=8.5)

    for i in range(n):
        for j, col in enumerate(cols):
            raw   = bool(cases[i].get(col, False))
            label = ("YES" if raw else "NO") if col != "forbidden_hit" else ("HIT!" if raw else "clean")
            color = C_DARK if data[i, j] > 0.5 else "#c0c0e0"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5,
                    color=color, fontweight="bold")

    ax.set_title("Pass / Fail Breakdown per Case", color="#e0e0f0",
                 fontsize=12, fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")

    pass_count = sum(1 for c in cases if c.get("passed"))
    ax.set_xlabel(f"{pass_count}/{n} cases passed  ({pass_count/max(n,1):.0%})",
                  color="#8888aa", fontsize=9)
    plt.tight_layout(pad=1.6)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [3/10]  {out.name}")


def plot_keyword_recall(cases: list[dict], out: Path):
    """Plot 04 — keyword recall per case with colour coding."""
    ids   = [c["id"][:22] for c in cases]
    kw    = [float(c.get("keyword_recall", 0)) for c in cases]
    n     = len(ids)

    colors = [_score_color(v) for v in kw]
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.5 + 1.5)))
    bars = ax.barh(range(n), kw, color=colors, alpha=0.85, edgecolor=C_DARK)
    for bar, v in zip(bars, kw):
        ax.text(max(v + 0.01, 0.02), bar.get_y() + bar.get_height() / 2,
                f"{v:.2f}", va="center", fontsize=8, color="#e0e0f0")

    ax.set_yticks(range(n))
    ax.set_yticklabels(ids, fontsize=8.5)
    ax.axvline(0.67, color=C_WARN, lw=1.5, ls="--", alpha=0.7, label="Min threshold (0.67)")
    ax.axvline(1.0,  color=C_PASS, lw=1.5, ls="--", alpha=0.5, label="Perfect (1.0)")
    ax.set_xlim(0, 1.15)
    _ax_style(ax, "Keyword Recall per Case  (green >= 0.8 | yellow >= 0.6 | red < 0.6)", "Recall", "Case ID")
    ax.legend(fontsize=8)
    _save(fig, out, "[4/10]")


def plot_latency(cases: list[dict], summary: dict, out: Path):
    """Plot 05 — latency histogram + per-case bar."""
    lats = [float(c.get("latency_ms", 0)) for c in cases]
    ids  = [c["id"][:18] for c in cases]

    fig, (ax_hist, ax_bar) = plt.subplots(1, 2, figsize=(13, 5),
                                           gridspec_kw={"width_ratios": [1, 2]})

    # Histogram
    ax_hist.hist(lats, bins=min(12, len(lats)), color=C_PURPLE, alpha=0.8,
                 edgecolor=C_DARK)
    avg = summary.get("avg_latency_ms", float(np.mean(lats)) if lats else 0)
    ax_hist.axvline(avg, color=C_AMBER, lw=2, ls="--", label=f"Mean = {avg:.0f} ms")
    _ax_style(ax_hist, "Latency Distribution", "ms", "Count")
    ax_hist.legend(fontsize=8)

    # Per-case horizontal bar
    colors_bar = [C_PASS if l < avg else C_WARN if l < avg * 1.5 else C_FAIL for l in lats]
    y_pos = np.arange(len(ids))
    ax_bar.barh(y_pos, lats, color=colors_bar, alpha=0.85, edgecolor=C_DARK)
    ax_bar.axvline(avg, color=C_AMBER, lw=1.5, ls="--", alpha=0.7)
    for i, (lat, yp) in enumerate(zip(lats, y_pos)):
        ax_bar.text(lat + max(avg * 0.01, 20), yp, f"{lat:.0f}ms",
                    va="center", fontsize=7.5, color="#e0e0f0")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(ids, fontsize=8)
    _ax_style(ax_bar, "Response Latency per Case", "Milliseconds", "")

    _save(fig, out, "[5/10]")


def plot_abstention(cases: list[dict], out: Path):
    """Plot 06 — should-abstain vs did-abstain 2x2 matrix."""
    tp = fp = tn = fn = 0
    for c in cases:
        should = bool(c.get("should_abstain", False))
        # abstention_ok = True means the model did the right thing
        ok = bool(c.get("abstention_ok", False))
        abstained = should and ok or (not should and not ok and c.get("abstention_ok") is False)
        # Rebuild from first principles
        did_abstain = bool(c.get("abstention_ok")) == should  # abstention_ok means correct
        # Cleaner: should=T & ok=T -> TP; should=T & ok=F -> FN
        #          should=F & ok=T -> TN; should=F & ok=F -> FP
        if should and ok:    tp += 1
        elif should and not ok: fn += 1
        elif not should and ok: tn += 1
        else:                fp += 1

    matrix = np.array([[tn, fp], [fn, tp]])
    labels = [["TN\n(Answered correctly)", "FP\n(Hallucinated)"],
              ["FN\n(Failed to abstain)", "TP\n(Correctly abstained)"]]

    cmap = LinearSegmentedColormap.from_list("abs", [C_FAIL, "#2a2a4a", C_PASS])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=max(matrix.max(), 1))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i,j]}\n{labels[i][j]}",
                    ha="center", va="center", fontsize=9,
                    color=C_DARK if matrix[i, j] == matrix.max() else "#e0e0f0",
                    fontweight="bold")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Did NOT Abstain", "Did Abstain"], fontsize=9)
    ax.set_yticklabels(["Should NOT Abstain", "Should Abstain"], fontsize=9)
    ax.set_title("Abstention Accuracy Matrix\n(Hallucination + Prompt-Injection Guard)",
                 color="#e0e0f0", fontsize=11, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a4a")
    _save(fig, out, "[6/10]")


def plot_score_distributions(cases: list[dict], out: Path):
    """Plot 07 — box plots of relevance, grounding, keyword recall."""
    metrics = {
        "Relevance":      [float(c.get("relevance_score", 0)) for c in cases],
        "Grounding":      [float(c.get("grounding_score", 0)) for c in cases],
        "Keyword Recall": [float(c.get("keyword_recall",  0)) for c in cases],
    }
    colors = [C_BLUE, C_MINT, C_AMBER]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(
        list(metrics.values()),
        patch_artist=True,
        notch=False,
        labels=list(metrics.keys()),
        medianprops=dict(color="#ffffff", lw=2),
        whiskerprops=dict(color="#8888aa"),
        capprops=dict(color="#8888aa"),
        flierprops=dict(marker="o", markerfacecolor=C_PINK, markersize=5, linestyle="none"),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    # Scatter individual points
    for i, (vals, color) in enumerate(zip(metrics.values(), colors), start=1):
        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(vals))
        ax.scatter([i + j for j in jitter], vals, color=color,
                   alpha=0.55, s=22, zorder=5)

    ax.axhline(0.8, color=C_PASS, lw=1.5, ls="--", alpha=0.6, label="Target (0.80)")
    ax.set_ylim(-0.05, 1.15)
    _ax_style(ax, "Score Distributions (all eval cases)", "", "Score")
    ax.legend(fontsize=8)
    _save(fig, out, "[7/10]")


def plot_retrieval_hits(cases: list[dict], out: Path):
    """Plot 08 — retrieval hit vs miss per case + chunk count."""
    ids  = [c["id"][:22] for c in cases]
    hits = [int(c.get("retrieval_hit", False)) for c in cases]
    n_chunks = [len(c.get("retrieved", [])) for c in cases]

    fig, (ax_hit, ax_chunks) = plt.subplots(1, 2, figsize=(13, max(4, len(ids) * 0.45 + 1.5)))

    # Left: hit/miss stacked bar
    misses = [1 - h for h in hits]
    y_pos  = np.arange(len(ids))
    ax_hit.barh(y_pos, hits,   color=C_PASS, alpha=0.85, edgecolor=C_DARK, label="Hit")
    ax_hit.barh(y_pos, misses, left=hits, color=C_FAIL, alpha=0.6, edgecolor=C_DARK, label="Miss")
    ax_hit.set_yticks(y_pos); ax_hit.set_yticklabels(ids, fontsize=8.5)
    ax_hit.set_xlim(0, 1.05)
    total_hit = sum(hits)
    _ax_style(ax_hit,
              f"Retrieval Hit per Case  ({total_hit}/{len(ids)} hit, "
              f"{total_hit/max(len(ids),1):.0%})",
              "0 = Miss / 1 = Hit", "")
    ax_hit.legend(fontsize=8)

    # Right: chunk count bar
    chunk_colors = [C_PASS if n >= 2 else C_WARN if n == 1 else C_FAIL for n in n_chunks]
    ax_chunks.barh(y_pos, n_chunks, color=chunk_colors, alpha=0.85, edgecolor=C_DARK)
    for yp, n in zip(y_pos, n_chunks):
        ax_chunks.text(n + 0.05, yp, str(n), va="center", fontsize=8, color="#e0e0f0")
    ax_chunks.set_yticks(y_pos); ax_chunks.set_yticklabels(ids, fontsize=8.5)
    _ax_style(ax_chunks, "Retrieved Chunks per Case", "# Chunks", "")

    _save(fig, out, "[8/10]")


def plot_retrieval_settings(report: dict, out: Path):
    """Plot 09 — active RAG configuration info panel."""
    retrieval = report.get("retrieval", {})
    summary   = report.get("summary",  {})
    model     = report.get("model", "unknown")

    lines: list[tuple[str, str]] = [
        ("Model",               model),
        ("Top-K",               str(retrieval.get("top_k", "?"))),
        ("Score Threshold",     str(retrieval.get("score_threshold", "?"))),
        ("Chunk Size",          str(retrieval.get("chunk_size", "?"))),
        ("Chunk Overlap",       str(retrieval.get("chunk_overlap", "?"))),
        ("Hybrid Retrieval",    "ON" if retrieval.get("hybrid_retrieval_enabled") else "OFF"),
        ("Multi-step Retrieval","ON" if retrieval.get("multi_step_retrieval_enabled") else "OFF"),
        ("Query Rewrite",       "ON" if retrieval.get("query_rewrite_enabled") else "OFF"),
        ("BM25 Candidates",     str(retrieval.get("bm25_candidates", "?"))),
        ("Reranker",            "ON" if retrieval.get("rerank_enabled") else "OFF"),
        ("Reranker Model",      str(retrieval.get("rerank_model") or "N/A")),
        ("Answer Verification", "ON" if retrieval.get("answer_verification_enabled") else "OFF"),
        ("--- Results ---",     ""),
        ("Cases",               str(summary.get("cases", "?"))),
        ("Pass Rate",           f"{summary.get('pass_rate', 0):.1%}"),
        ("Avg Relevance",       f"{summary.get('avg_relevance', 0):.3f}"),
        ("Avg Grounding",       f"{summary.get('avg_grounding', 0):.3f}"),
        ("Retrieval Hit Rate",  f"{summary.get('retrieval_hit_rate', 0):.1%}"),
        ("Avg KW Recall",       f"{summary.get('avg_keyword_recall', 0):.3f}"),
        ("Avg Latency",         f"{summary.get('avg_latency_ms', 0):.0f} ms"),
        ("Abstention Acc",      f"{summary.get('abstention_accuracy', 0):.1%}"),
    ]

    fig, ax = plt.subplots(figsize=(7, max(6, len(lines) * 0.38 + 1.5)))
    ax.set_facecolor("#0f0f1a")
    ax.axis("off")
    fig.patch.set_facecolor("#0f0f1a")

    y = 0.97
    step = 0.97 / max(len(lines), 1)
    for key, val in lines:
        if key.startswith("---"):
            ax.axhline(y + step * 0.3, color="#2a2a4a", lw=1, xmin=0.02, xmax=0.98)
            y -= step * 0.4
            continue
        is_result = summary and key in {"Pass Rate", "Avg Relevance", "Avg Grounding",
                                        "Retrieval Hit Rate", "Avg KW Recall",
                                        "Avg Latency", "Abstention Acc"}
        val_color = C_BLUE
        if is_result:
            try:
                v = float(val.replace("%","").replace("ms","").strip()) / (100 if "%" in val else 1)
                val_color = _score_color(v)
            except Exception:
                pass
        ax.text(0.03, y, key + ":", color="#8888aa", fontsize=9.5,
                transform=ax.transAxes, va="top")
        ax.text(0.52, y, val,       color=val_color,  fontsize=9.5,
                transform=ax.transAxes, va="top", fontweight="bold")
        y -= step

    ax.set_title("Active RAG Configuration & Results",
                 color="#e0e0f0", fontsize=12, fontweight="bold", pad=10)
    plt.tight_layout(pad=1.6)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [9/10]  {out.name}")


def plot_ablation(ablation: list[dict], out: Path):
    """Plot 10 — ablation: active vs broader retrieval config."""
    if not ablation or len(ablation) < 2:
        print("  [10/10] ablation — skipped (no ablation data).")
        # Create a placeholder
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "No ablation data.\nRe-run with --ablation flag.",
                ha="center", va="center", color="#8888aa", fontsize=13,
                transform=ax.transAxes)
        ax.axis("off")
        fig.patch.set_facecolor("#0f0f1a")
        _save(fig, out, "[10/10]")
        return

    metrics_to_plot = ["pass_rate", "avg_relevance", "avg_grounding",
                       "retrieval_hit_rate", "avg_keyword_recall"]
    labels = ["Pass Rate", "Avg Relevance", "Avg Grounding",
              "Retrieval Hit", "KW Recall"]
    colors = [C_BLUE, C_PINK]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (cfg, color) in enumerate(zip(ablation[:2], colors)):
        vals = [cfg["summary"].get(m, 0) for m in metrics_to_plot]
        bars = ax.bar(x + (i - 0.5) * width, vals, width,
                      color=color, alpha=0.85, edgecolor=C_DARK,
                      label=cfg.get("name", f"Config {i+1}").capitalize())
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8, color="#e0e0f0")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.axhline(0.8, color=C_PASS, lw=1.5, ls="--", alpha=0.6, label="Target (0.80)")
    ax.set_ylim(0, 1.15)
    _ax_style(ax, "Ablation: Active vs Broader Retrieval Config",
              "Metric", "Score")
    ax.legend(fontsize=9)
    _save(fig, out, "[10/10]")


def plot_chrf_table(cases: list[dict], summary: dict, out: Path):
    """Plot 11 — A table showing ChrF++ scores."""
    fig, ax = plt.subplots(figsize=(12, len(cases) * 0.4 + 1.5))
    ax.axis("off")
    ax.set_facecolor("#161626")
    fig.patch.set_facecolor("#161626")

    col_labels = ["Case ID", "Question (Truncated)", "ChrF++", "Rel", "Pass"]
    table_data = []
    
    for c in cases:
        chrf = c.get("chrf_score", 0.0)
        rel = c.get("relevance_score", 0.0)
        passed = "YES" if c.get("passed") else "NO"
        
        q = c.get("question", "")
        if len(q) > 60:
            q = q[:57] + "..."
            
        table_data.append([c.get("id", ""), q, f"{chrf:.3f}", f"{rel:.3f}", passed])
        
    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellColours=[["#1c1c33"] * 5 for _ in cases],
        loc="center",
        cellLoc="center"
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    col_widths = [0.2, 0.45, 0.12, 0.12, 0.11]
    for row in range(len(cases) + 1):
        for col in range(5):
            cell = table.get_celld().get((row, col))
            if cell:
                cell.set_width(col_widths[col])
                cell.set_edgecolor("#2a2a4a")
                if row == 0:
                    cell.set_facecolor("#2a2a4a")
                    cell.set_text_props(color="#ffffff", weight="bold")
                else:
                    if col == 4:
                        cell.set_text_props(color=C_PASS if table_data[row-1][4] == "YES" else C_FAIL, weight="bold")
                    elif col == 1:
                        cell.set_text_props(color="#d0d0e0", ha="left") # Left align question
                    else:
                        cell.set_text_props(color="#d0d0e0")

    ax.set_title(f"ChrF++ Scores per Case (Avg: {summary.get('avg_chrf', 0.0):.3f})", 
                 color="#e0e0f0", fontsize=12, fontweight="bold", pad=20)
    
    _save(fig, out, "[11/11]")


# ── Main orchestrator ──────────────────────────────────────────────────────────

def make_rag_plots(report: dict, out_dir: Path) -> None:
    """Generate all 10 RAG/LLM evaluation plots from a report dict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    summary  = report.get("summary", {})
    cases    = report.get("cases",   [])
    ablation = report.get("ablation", [])

    if not cases:
        print("  [WARN] Report contains no per-case data — cannot plot.")
        return

    plot_summary_radar    (summary,          out_dir / "01_summary_radar.png")
    plot_per_case_scores  (cases,            out_dir / "02_per_case_scores.png")
    plot_pass_fail_heatmap(cases,            out_dir / "03_pass_fail_heatmap.png")
    plot_keyword_recall   (cases,            out_dir / "04_keyword_recall.png")
    plot_latency          (cases, summary,   out_dir / "05_latency.png")
    plot_abstention       (cases,            out_dir / "06_abstention.png")
    plot_score_distributions(cases,          out_dir / "07_score_distributions.png")
    plot_retrieval_hits   (cases,            out_dir / "08_retrieval_hits.png")
    plot_retrieval_settings(report,          out_dir / "09_retrieval_settings.png")
    plot_ablation         (ablation,         out_dir / "10_ablation.png")
    plot_chrf_table       (cases, summary,   out_dir / "11_chrf_table.png")

    print(f"\n  All plots saved to: {out_dir.resolve()}")
    _print_summary(summary)


def _print_summary(s: dict) -> None:
    n = s.get("cases", 0)
    print("\n" + "=" * 55)
    print("  RAG + LLM Evaluation Summary")
    print("=" * 55)
    rows = [
        ("Cases evaluated",    str(n)),
        ("Pass rate",          f"{s.get('pass_rate',          0):.1%}"),
        ("Avg relevance",      f"{s.get('avg_relevance',      0):.3f}"),
        ("Avg grounding",      f"{s.get('avg_grounding',      0):.3f}"),
        ("Retrieval hit rate", f"{s.get('retrieval_hit_rate', 0):.1%}"),
        ("Avg keyword recall", f"{s.get('avg_keyword_recall', 0):.3f}"),
        ("Avg ChrF++",         f"{s.get('avg_chrf',           0):.3f}"),
        ("Abstention acc.",    f"{s.get('abstention_accuracy',0):.1%}"),
        ("Avg latency",        f"{s.get('avg_latency_ms',     0):.0f} ms"),
    ]
    for k, v in rows:
        print(f"  {k:<25} {v}")
    print("=" * 55)
    pr = s.get("pass_rate", 0)
    verdict = "GOOD" if pr >= 0.8 else "NEEDS IMPROVEMENT" if pr >= 0.6 else "POOR"
    colors_v = {">= 0.8": "green", ">= 0.6": "yellow", "< 0.6": "red"}
    print(f"\n  Verdict: {verdict}  (target >= 80%)\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="RAG + LLM evaluation dashboard for the Credit-Risk chatbot.")
    ap.add_argument("--live",           action="store_true",
                    help="Run rag_eval.py live against the backend, then plot.")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="(live mode) Skip LLM generation, test retrieval only.")
    ap.add_argument("--ablation",       action="store_true",
                    help="(live mode) Also run ablation comparison.")
    ap.add_argument("--model",          default="llama-1b",
                    choices=["llama-1b", "llama-3b"],
                    help="LLM model to evaluate (default: llama-1b).")
    ap.add_argument("--report",         default="",
                    help="Path to a pre-saved rag_eval JSON report.")
    ap.add_argument("--out-dir",        default="",
                    help="Output folder (default: eval_rag/<timestamp>).")
    args = ap.parse_args()

    # Build timestamped output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir   = Path(args.out_dir) if args.out_dir else Path("eval_rag") / timestamp

    print(f"\n{'='*55}")
    print("  RAG + LLM Evaluation Dashboard")
    print(f"{'='*55}")
    print(f"  Mode         : {'LIVE' if args.live else 'REPORT'}")
    print(f"  Output folder: {out_dir}")
    print(f"{'='*55}\n")

    if args.live:
        # ── Live mode ──────────────────────────────────────────────
        if not _EVAL_PY.exists():
            print(f"[ERR] Cannot find rag_eval.py at {_EVAL_PY}")
            sys.exit(1)
        tmp_report = out_dir / "rag_report.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        print("[1/2] Running RAG eval pipeline...")
        report = run_live_eval(
            model=args.model,
            retrieval_only=args.retrieval_only,
            ablation=args.ablation,
            output_json=tmp_report,
        )
        print(f"      Report saved to: {tmp_report}")
    elif args.report:
        # ── Report mode ────────────────────────────────────────────
        rpath = Path(args.report)
        if not rpath.exists():
            print(f"[ERR] Report file not found: {rpath}")
            print("      Run rag_eval.py first:")
            print("        python BACKEND/eval/rag_eval.py --output rag_report.json")
            sys.exit(1)
        print(f"[1/2] Loading report from: {rpath}")
        with open(rpath, encoding="utf-8") as f:
            report = json.load(f)
    else:
        print("[ERR] Specify either --live or --report <path>")
        print("\nExamples:")
        print("  python evaluate_rag.py --live")
        print("  python evaluate_rag.py --live --retrieval-only")
        print("  python evaluate_rag.py --report rag_report.json")
        sys.exit(1)

    print("[2/2] Building plots...\n")
    make_rag_plots(report, out_dir)


if __name__ == "__main__":
    main()
