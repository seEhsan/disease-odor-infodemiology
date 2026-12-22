#!/usr/bin/env python3
"""
Task 2: Human Validation — Cohen's Kappa & Classification Performance Evaluation.

Run this script AFTER filling in `manual_stance` in:
  ./tables/human_validation_sample.csv

Merges human annotations with ./data/processed/validation_key_automated.csv and computes:
  - Cohen's Kappa (Overall, Arabic-only, English-only) with 95% asymptotic CI & Landis-Koch tier
  - Accuracy, Macro Precision/Recall/F1, Weighted Precision/Recall/F1 (Overall, AR, EN)
  - Per-class Precision, Recall, F1-score, and Support
  - 300 DPI Confusion Matrix figure -> ./figures/fig4_validation_confusion_matrix.png

Outputs:
  - ./tables/validation_metrics.csv
  - ./figures/fig4_validation_confusion_matrix.png
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
IN_HUMAN = ROOT / "tables" / "human_validation_sample.csv"
IN_KEY = ROOT / "data" / "processed" / "validation_key_automated.csv"
OUT_METRICS = ROOT / "tables" / "validation_metrics.csv"
OUT_FIG = ROOT / "figures" / "fig4_validation_confusion_matrix.png"

STANCE_LABELS = [
    "Healthcare Worker Observation",
    "Negative / Null Report",
    "Skepticism / Humor",
    "Personal / Caregiver Anecdotal Experience",
    "Agreement / Curiosity / Cultural-Historical Reference",
]

SHORT_LABELS = {
    "Healthcare Worker Observation": "HCW Obs.",
    "Negative / Null Report": "Negative / Null",
    "Skepticism / Humor": "Skepticism / Humor",
    "Personal / Caregiver Anecdotal Experience": "Personal / Caregiver",
    "Agreement / Curiosity / Cultural-Historical Reference": "Agreement / Curiosity",
}

ALIAS_MAP = {
    # Numeric shortcuts from annotation_guidelines.md
    "1": "Healthcare Worker Observation",
    "2": "Negative / Null Report",
    "3": "Skepticism / Humor",
    "4": "Personal / Caregiver Anecdotal Experience",
    "5": "Agreement / Curiosity / Cultural-Historical Reference",
    # Canonical & common shorthand strings (lowercased)
    "healthcare worker observation": "Healthcare Worker Observation",
    "healthcare worker": "Healthcare Worker Observation",
    "hcw": "Healthcare Worker Observation",
    "negative / null report": "Negative / Null Report",
    "negative/null report": "Negative / Null Report",
    "negative / null": "Negative / Null Report",
    "null report": "Negative / Null Report",
    "null": "Negative / Null Report",
    "skepticism / humor": "Skepticism / Humor",
    "skepticism/humor": "Skepticism / Humor",
    "skepticism": "Skepticism / Humor",
    "humor": "Skepticism / Humor",
    "personal / caregiver anecdotal experience": "Personal / Caregiver Anecdotal Experience",
    "personal/caregiver anecdotal experience": "Personal / Caregiver Anecdotal Experience",
    "personal / caregiver experience": "Personal / Caregiver Anecdotal Experience",
    "personal": "Personal / Caregiver Anecdotal Experience",
    "caregiver": "Personal / Caregiver Anecdotal Experience",
    "agreement / curiosity / cultural-historical reference": "Agreement / Curiosity / Cultural-Historical Reference",
    "agreement/curiosity/cultural-historical reference": "Agreement / Curiosity / Cultural-Historical Reference",
    "agreement / curiosity": "Agreement / Curiosity / Cultural-Historical Reference",
    "agreement": "Agreement / Curiosity / Cultural-Historical Reference",
    "curiosity": "Agreement / Curiosity / Cultural-Historical Reference",
}


def normalize_stance(val: object) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    key = s.lower()
    return ALIAS_MAP.get(key, s)


def cohens_kappa_with_ci(y_true: list[str], y_pred: list[str], labels: list[str]) -> tuple[float, float, float]:
    """Compute unweighted Cohen's Kappa and asymptotic 95% CI."""
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=float)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1.0

    po = np.trace(cm) / n
    row_m = cm.sum(axis=1) / n
    col_m = cm.sum(axis=0) / n
    pe = float(np.sum(row_m * col_m))

    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0, float("nan"), float("nan")

    kappa = (po - pe) / (1.0 - pe)
    # Standard error (Fleiss / Cohen asymptotic approximation)
    se = math.sqrt(max(0.0, po * (1.0 - po)) / (n * (1.0 - pe) ** 2))
    ci_low = max(-1.0, kappa - 1.96 * se)
    ci_high = min(1.0, kappa + 1.96 * se)
    return float(kappa), float(ci_low), float(ci_high)


def landis_koch(k: float) -> str:
    if math.isnan(k):
        return "N/A"
    if k < 0:
        return "Poor (<0.00)"
    if k <= 0.20:
        return "Slight (0.00-0.20)"
    if k <= 0.40:
        return "Fair (0.21-0.40)"
    if k <= 0.60:
        return "Moderate (0.41-0.60)"
    if k < 0.81:
        return "Substantial (0.61-0.80)"
    return "Almost Perfect (0.81-1.00)"


def compute_classification_metrics(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> tuple[dict[str, float], list[dict[str, object]], np.ndarray]:
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1

    n = int(cm.sum())
    acc = float(np.trace(cm) / n) if n else float("nan")
    kappa, k_lo, k_hi = cohens_kappa_with_ci(y_true, y_pred, labels)

    per_class = []
    precisions, recalls, f1s, supports = [], [], [], []
    for i, lab in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        supp = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append(
            {
                "class": lab,
                "support_human": supp,
                "predicted_auto": int(cm[:, i].sum()),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
            }
        )
        if supp > 0 or int(cm[:, i].sum()) > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)
            supports.append(supp)

    macro_p = float(np.mean(precisions)) if precisions else 0.0
    macro_r = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    total_supp = sum(supports)
    if total_supp > 0:
        w_p = float(sum(p * s for p, s in zip(precisions, supports)) / total_supp)
        w_r = float(sum(r * s for r, s in zip(recalls, supports)) / total_supp)
        w_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_supp)
    else:
        w_p = w_r = w_f1 = 0.0

    summary = {
        "n_evaluated": n,
        "accuracy": round(acc, 4),
        "cohens_kappa": round(kappa, 4),
        "kappa_ci95_low": round(k_lo, 4) if not math.isnan(k_lo) else np.nan,
        "kappa_ci95_high": round(k_hi, 4) if not math.isnan(k_hi) else np.nan,
        "kappa_interpretation": landis_koch(kappa),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(w_p, 4),
        "weighted_recall": round(w_r, 4),
        "weighted_f1": round(w_f1, 4),
    }
    return summary, per_class, cm


def plot_confusion_matrix(cm: np.ndarray, kappa: float, acc: float, n_eval: int) -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    short = [SHORT_LABELS[s] for s in STANCE_LABELS]
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=300)
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.8,
        linecolor="#E5E7EB",
        cbar_kws={"label": "Row-Normalized Agreement (% of Human Ground Truth)", "shrink": 0.85},
        xticklabels=short,
        yticklabels=short,
        annot_kws={"size": 9.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Automated NLP Classifier Stance", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Human Rater Ground-Truth Stance", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(
        f"Human Validation Confusion Matrix (N = {n_eval} | Cohen's κ = {kappa:.3f}, Accuracy = {acc*100:.1f}%)",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    plt.xticks(rotation=22, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not IN_HUMAN.exists() or not IN_KEY.exists():
        print(f"ERROR: Missing required files ({IN_HUMAN} or {IN_KEY}). Run scripts/03_prepare_validation.py first.")
        sys.exit(1)

    # Auto-detect delimiter (handles standard comma CSV and Excel locale semicolon CSV)
    first_line = IN_HUMAN.read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if (";" in first_line and "," not in first_line) else ","
    human_df = pd.read_csv(IN_HUMAN, encoding="utf-8-sig", sep=sep)
    key_df = pd.read_csv(IN_KEY, encoding="utf-8-sig")

    if "manual_stance" not in human_df.columns:
        print("ERROR: Column `manual_stance` not found in human_validation_sample.csv.")
        sys.exit(1)

    human_df["human_stance_norm"] = human_df["manual_stance"].apply(normalize_stance)
    merged = human_df.merge(
        key_df[["comment_id", "automated_stance", "automated_diseases"]],
        on="comment_id",
        how="inner",
        validate="one_to_one",
    )

    missing_mask = merged["human_stance_norm"] == ""
    n_missing = int(missing_mask.sum())
    if n_missing == len(merged):
        print("No rows have been manually labeled yet (`manual_stance` is empty).")
        print(f"Please fill in `manual_stance` in {IN_HUMAN} using ./tables/annotation_guidelines.md, then re-run.")
        sys.exit(1)
    if n_missing > 0:
        print(f"WARNING: {n_missing} of {len(merged)} rows are still blank in `manual_stance`; evaluating the {len(merged) - n_missing} completed rows.")
        merged = merged[~missing_mask].copy()

    invalid_vals = sorted(set(merged["human_stance_norm"]) - set(STANCE_LABELS))
    if invalid_vals:
        print("ERROR: Unrecognized label(s) found in `manual_stance`:")
        for v in invalid_vals:
            cids = merged.loc[merged["human_stance_norm"] == v, "comment_id"].tolist()[:5]
            print(f"  - {v!r} (e.g. {cids})")
        print("Valid labels are 1-5 or exact strings from ./tables/annotation_guidelines.md.")
        sys.exit(1)

    metric_rows: list[dict[str, object]] = []
    overall_cm = None
    overall_summary = None

    for scope_name, sub in [
        ("Overall (AR + EN)", merged),
        ("Arabic (Facebook)", merged[merged["language"] == "Arabic"]),
        ("English (Reddit)", merged[merged["language"] == "English"]),
    ]:
        if len(sub) == 0:
            continue
        summary, per_class, cm = compute_classification_metrics(
            sub["human_stance_norm"].tolist(),
            sub["automated_stance"].tolist(),
            STANCE_LABELS,
        )
        row = {"scope": scope_name, "row_type": "summary", "class": "ALL", **summary}
        metric_rows.append(row)
        if scope_name == "Overall (AR + EN)":
            overall_cm = cm
            overall_summary = summary
        for pc in per_class:
            metric_rows.append(
                {
                    "scope": scope_name,
                    "row_type": "per_class",
                    "class": pc["class"],
                    "n_evaluated": pc["support_human"],
                    "accuracy": np.nan,
                    "cohens_kappa": np.nan,
                    "kappa_ci95_low": np.nan,
                    "kappa_ci95_high": np.nan,
                    "kappa_interpretation": "",
                    "macro_precision": pc["precision"],
                    "macro_recall": pc["recall"],
                    "macro_f1": pc["f1_score"],
                    "weighted_precision": np.nan,
                    "weighted_recall": np.nan,
                    "weighted_f1": np.nan,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUT_METRICS, index=False, encoding="utf-8-sig")

    if overall_cm is not None and overall_summary is not None:
        plot_confusion_matrix(
            overall_cm,
            float(overall_summary["cohens_kappa"]),
            float(overall_summary["accuracy"]),
            int(overall_summary["n_evaluated"]),
        )

    print("=== HUMAN VALIDATION RESULTS ===")
    sum_df = metrics_df[metrics_df["row_type"] == "summary"]
    print(
        sum_df[
            [
                "scope",
                "n_evaluated",
                "accuracy",
                "cohens_kappa",
                "kappa_ci95_low",
                "kappa_ci95_high",
                "kappa_interpretation",
                "macro_f1",
                "weighted_f1",
            ]
        ].to_string(index=False)
    )
    print("\n=== PER-CLASS PERFORMANCE (BY SCOPE) ===")
    pc_df = metrics_df[metrics_df["row_type"] == "per_class"].rename(
        columns={"n_evaluated": "human_support", "macro_precision": "precision", "macro_recall": "recall", "macro_f1": "f1"}
    )
    print(pc_df[["scope", "class", "human_support", "precision", "recall", "f1"]].to_string(index=False))
    print(f"\nSaved metrics -> {OUT_METRICS}")
    print(f"Saved 300 DPI confusion matrix -> {OUT_FIG}")


if __name__ == "__main__":
    main()
