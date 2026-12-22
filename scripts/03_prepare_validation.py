#!/usr/bin/env python3
"""
Task 1: Stratified Blind Human Validation Sample Generator.

Loads ./data/processed/annotated_comments.csv and draws a reproducible stratified
random sample of 150 comments (75 Arabic Facebook + 75 English Reddit, random_state=42),
ensuring representation across all 5 stance categories using a minimum-floor +
proportional largest-remainder allocation.

Outputs:
  - ./tables/human_validation_sample.csv       (STRICTLY BLIND: no automated labels)
  - ./data/processed/validation_key_automated.csv (hidden automated key for evaluation)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_ANNOTATED = ROOT / "data" / "processed" / "annotated_comments.csv"
OUT_BLIND = ROOT / "tables" / "human_validation_sample.csv"
OUT_KEY = ROOT / "data" / "processed" / "validation_key_automated.csv"

SEED = 42
TARGET_PER_LANG = 75
MIN_PER_STANCE = 8

STANCE_ORDER = [
    "Personal / Caregiver Anecdotal Experience",
    "Healthcare Worker Observation",
    "Agreement / Curiosity / Cultural-Historical Reference",
    "Negative / Null Report",
    "Skepticism / Humor",
]


def allocate_strata(counts: dict[str, int], target: int, min_floor: int) -> dict[str, int]:
    """Allocate `target` samples across strata with minimum floor + proportional remainder."""
    alloc: dict[str, int] = {}
    for k, avail in counts.items():
        alloc[k] = min(avail, min_floor)

    remaining = target - sum(alloc.values())
    if remaining < 0:
        # Fallback to pure proportional if min_floor * classes > target
        total_avail = sum(counts.values())
        exact = {k: target * v / total_avail for k, v in counts.items()}
        alloc = {k: int(math.floor(x)) for k, x in exact.items()}
        rem = target - sum(alloc.values())
        for k in sorted(exact, key=lambda c: -(exact[c] - alloc[c]))[:rem]:
            alloc[k] += 1
        return alloc

    if remaining > 0:
        slack = {k: counts[k] - alloc[k] for k in counts if counts[k] > alloc[k]}
        total_slack = sum(slack.values())
        exact_extra = {k: remaining * s / total_slack for k, s in slack.items()}
        floor_extra = {k: min(slack[k], int(math.floor(x))) for k, x in exact_extra.items()}
        for k, v in floor_extra.items():
            alloc[k] += v

        leftover = target - sum(alloc.values())
        if leftover > 0:
            ranked = sorted(
                [k for k in slack if alloc[k] < counts[k]],
                key=lambda c: (-(exact_extra[c] - floor_extra[c]), -counts[c], c),
            )
            for k in ranked[:leftover]:
                alloc[k] += 1

    assert sum(alloc.values()) == target, f"Allocation sum mismatch: {alloc}"
    for k, n in alloc.items():
        assert n <= counts[k], f"Over-allocated {k}: {n} > {counts[k]}"
    return alloc


def main() -> None:
    df = pd.read_csv(IN_ANNOTATED, encoding="utf-8-sig")
    dis_cols = [c for c in df.columns if c.startswith("dis__")]

    sampled_parts: list[pd.DataFrame] = []
    print("=== STRATIFIED SAMPLING ALLOCATION (random_state=42) ===")

    for lang_idx, lang in enumerate(["Arabic", "English"]):
        sub = df[df["language"] == lang].copy()
        counts = {st: int((sub["stance"] == st).sum()) for st in STANCE_ORDER}
        alloc = allocate_strata(counts, TARGET_PER_LANG, MIN_PER_STANCE)

        print(f"\n{lang} (pool={len(sub)}, target={TARGET_PER_LANG}):")
        for st_idx, st in enumerate(STANCE_ORDER):
            n_take = alloc[st]
            stratum = sub[sub["stance"] == st].sort_values("comment_id")
            if n_take > 0:
                chosen = stratum.sample(n=n_take, random_state=SEED + lang_idx * 100 + st_idx)
                sampled_parts.append(chosen)
            print(f"  - {st:55s}: sampled {n_take:2d} / {counts[st]:3d} available")

    sample_df = pd.concat(sampled_parts, ignore_index=True)

    # Shuffle deterministically so rater cannot infer stance from row order
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(sample_df))
    sample_df = sample_df.iloc[perm].reset_index(drop=True)

    # 1. Blind export for human rater (NO automated labels)
    blind_df = pd.DataFrame(
        {
            "comment_id": sample_df["comment_id"],
            "language": sample_df["language"],
            "source_platform": sample_df["source_platform"],
            "original_text": sample_df["original_text"],
            "manual_stance": "",
            "manual_disease_notes": "",
        }
    )
    OUT_BLIND.parent.mkdir(parents=True, exist_ok=True)
    blind_df.to_csv(OUT_BLIND, index=False, encoding="utf-8-sig")

    # 2. Hidden automated ground-truth key
    def summarize_diseases(row: pd.Series) -> str:
        active = [
            c.replace("dis__", "")
            for c in dis_cols
            if c != "dis__Parkinson's (Total)" and int(row[c]) == 1
        ]
        return "; ".join(active) if active else "None"

    key_df = pd.DataFrame(
        {
            "comment_id": sample_df["comment_id"],
            "post_id": sample_df["post_id"],
            "language": sample_df["language"],
            "source_platform": sample_df["source_platform"],
            "subreddit_or_source": sample_df["subreddit_or_source"],
            "automated_stance": sample_df["stance"],
            "automated_diseases": [summarize_diseases(r) for _, r in sample_df.iterrows()],
        }
    )
    for c in dis_cols:
        key_df[c] = sample_df[c].values

    OUT_KEY.parent.mkdir(parents=True, exist_ok=True)
    key_df.to_csv(OUT_KEY, index=False, encoding="utf-8-sig")

    print(f"\nSaved blind human validation sheet (n={len(blind_df)}) -> {OUT_BLIND}")
    print(f"Saved hidden automated key (n={len(key_df)}) -> {OUT_KEY}")
    print("Verification: zero automated label columns present in human_validation_sample.csv.")


if __name__ == "__main__":
    main()
