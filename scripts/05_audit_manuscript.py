#!/usr/bin/env python3
"""
Task 3: Manuscript Audit Checklist & Programmatic Numerical Cross-Check.

1. Scans ./paper/manuscript.md for every occurrence of `[VERIFY_REF]` and exports
   ./tables/verify_refs_checklist.csv (`line_number`, `context_snippet`, `ref_topic`,
   `suggested_search_query`).
2. Programmatically cross-checks all sample counts, percentages, Chi-square values,
   p-values, Cramer's V, Odds Ratios, 95% CIs, and Phi effect sizes in
   ./paper/manuscript.md against:
     - ./tables/preprocessing_summary.csv
     - ./tables/disease_counts.csv
     - ./tables/stance_distribution.csv
     - ./tables/cross_linguistic_stats.csv
     - ./tables/bilingual_odor_lexicon.csv
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT = ROOT / "paper" / "manuscript.md"
OUT_CHECKLIST = ROOT / "tables" / "verify_refs_checklist.csv"

TAB_PREP = ROOT / "tables" / "preprocessing_summary.csv"
TAB_DIS = ROOT / "tables" / "disease_counts.csv"
TAB_ST = ROOT / "tables" / "stance_distribution.csv"
TAB_STATS = ROOT / "tables" / "cross_linguistic_stats.csv"
TAB_LEX = ROOT / "tables" / "bilingual_odor_lexicon.csv"
TAB_VAL = ROOT / "tables" / "validation_metrics.csv"
TAB_SENS = ROOT / "tables" / "sensitivity_parkinsons_only.csv"


def infer_topic_and_query(line: str, section: str) -> tuple[str, str]:
    low = line.lower()
    if "trivedi" in low or "perillaldehyde" in low or "hippuric" in low or "manchester" in low or "sebum" in low:
        return (
            "Parkinson's sebum VOCs / Joy Milne GC-MS study",
            'Trivedi Barran Milne "Discovery of volatile biomarkers of Parkinson\'s disease from sebum" ACS Central Science 2019',
        )
    if "joy milne" in low or "retired scottish nurse" in low:
        return (
            "Joy Milne hyperosmia Parkinson's case history",
            '"Joy Milne" Parkinson\'s disease hyperosmia smell T-shirt Manchester',
        )
    if "shirasu" in low or "fetor hepaticus" in low or "prior to modern laboratory" in low or "bedside smell" in low:
        return (
            "Clinical disease odors & classical VOC review",
            'Shirasu Touhara "The scent of disease" Journal of Biochemistry 2011 OR Bijland Smulders "Smelling the diagnosis" 2013',
        )
    if "bijland" in low:
        return (
            "Historical & bedside olfactory diagnosis review",
            'Bijland Bomers Smulders "Smelling the diagnosis" Netherlands Journal of Medicine 2013',
        )
    if "nakhleh" in low or "haick" in low or "electronic nose" in low or "e-nose" in low:
        return (
            "Volatolomics GC-MS / electronic nose multi-disease detection",
            'Nakhleh Haick "Diagnosis and classification of 17 diseases" ACS Nano 2017 volatile organic compounds',
        )
    if "eysenbach" in low or "infodemiology" in low:
        return (
            "Infodemiology foundational framework",
            'Eysenbach "Infodemiology and infoveillance" JMIR 2009',
        )
    if "pirrone" in low or "canine" in low or "sniffer dogs" in low:
        return (
            "Canine olfactory detection of cancer / prodromal anosmia",
            'Pirrone Albertini "Olfactory detection of cancer by trained sniffer dogs" 2017 AND Doty 2012 Parkinson olfactory dysfunction',
        )
    if "doty" in low:
        return (
            "Olfactory dysfunction / prodromal anosmia in Parkinson's disease",
            'Doty "Olfactory dysfunction in Parkinson disease" Nature Reviews Neurology 2012',
        )
    if "murphy" in low or "olfactory bulb pathology" in low:
        return (
            "Prodromal olfactory impairment in Alzheimer's & Parkinson's",
            'Murphy "Olfactory and other sensory impairments in Alzheimer disease" Nature Reviews Neurology 2019',
        )
    if "arabert" in low or "arabic health discourse" in low or "orthographic variability" in low:
        return (
            "Arabic NLP & Arabic health infodemiology",
            'Antoun Baly Hajj "AraBERT" LREC 2020 AND Arabic social media health infodemiology NLP review',
        )
    if "drug-naive" in low or "medication" in low or "levodopa" in low:
        return (
            "Medication confounding in Parkinson's sebum volatolomics",
            'Parkinson\'s disease sebum VOCs drug-naive medicated levodopa confounding GC-MS Barran',
        )
    if "acetone" in low or "ketoacidosis" in low or "ketone" in low:
        return (
            "Exhaled acetone & ketones in diabetes / DKA",
            'exhaled breath acetone diabetic ketoacidosis VOCs GC-MS systematic review',
        )
    if "putrescine" in low or "cadaverine" in low or "fungating" in low or "palliative" in low:
        return (
            "Putrescine, cadaverine & malignant/necrotic wound odors",
            'putrescine cadaverine volatile sulfur compounds malignant fungating wounds odor oncology palliative',
        )
    return (
        f"General citation in {section}",
        re.sub(r"\[VERIFY_REF\]|[*_`#]", "", line).strip()[:120],
    )


def extract_verify_refs(lines: list[str]) -> list[dict[str, object]]:
    checklist: list[dict[str, object]] = []
    current_section = "Header / Abstract"
    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("#"):
            current_section = stripped.lstrip("#").strip()
        if "[VERIFY_REF]" in raw_line:
            # Skip explanatory meta-note describing the [VERIFY_REF] tag itself
            if stripped.startswith("*(Note:") and "tagged" in stripped:
                continue
            # Split per individual `[VERIFY_REF]` occurrence (handles backtick-wrapped tags)
            parts = re.split(r"(?<=`\[VERIFY_REF\]`)\.?[ \t]+|(?<=\[VERIFY_REF\])\.?[ \t]+", stripped)
            for part in parts:
                if "[VERIFY_REF]" not in part:
                    continue
                snippet = re.sub(r"\s+", " ", part).strip()
                if len(snippet) > 220:
                    snippet = snippet[:217] + "..."
                topic, query = infer_topic_and_query(part, current_section)
                checklist.append(
                    {
                        "line_number": idx,
                        "section": current_section,
                        "context_snippet": snippet,
                        "ref_topic": topic,
                        "suggested_search_query": query,
                    }
                )
    return checklist


def parse_md_table(lines: list[str], anchor_substr: str) -> list[list[str]]:
    """Extract Markdown table rows immediately following a header line containing anchor_substr."""
    start = -1
    for i, line in enumerate(lines):
        if anchor_substr in line:
            start = i
            break
    if start == -1:
        return []
    rows = []
    in_table = False
    for line in lines[start + 1 :]:
        s = line.strip()
        if s.startswith("|"):
            in_table = True
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                continue
            rows.append(cells)
        elif in_table:
            break
    return rows


def clean_num(text: str) -> str:
    return re.sub(r"[,*`%$<>]", "", text).strip()


def audit_manuscript_numbers(text: str, lines: list[str]) -> tuple[int, list[str]]:
    checks_passed = 0
    mismatches: list[str] = []

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal checks_passed
        if cond:
            checks_passed += 1
        else:
            mismatches.append(f"[MISMATCH] {label}: {detail}")

    prep = pd.read_csv(TAB_PREP, encoding="utf-8-sig")
    dis = pd.read_csv(TAB_DIS, encoding="utf-8-sig")
    st = pd.read_csv(TAB_ST, encoding="utf-8-sig")
    stats = pd.read_csv(TAB_STATS, encoding="utf-8-sig")
    lex = pd.read_csv(TAB_LEX, encoding="utf-8-sig")

    # 1. Cross-check Table 1 (Preprocessing Funnel)
    t1 = parse_md_table(lines, "Table 1. Multi-Platform Preprocessing")
    stage_map = {
        "1. Raw harmonized": "1_raw_harmonized_comments",
        "2. Removed truncated": "2_removed_truncated_stubs",
        "3. Removed exact": "3_removed_exact_duplicates",
        "4. Removed near": "4_removed_near_duplicates",
        "5. Removed noise": "5_removed_noise_and_off_topic",
        "6. Removed redundant": "6_removed_redundant_same_author_json",
        "7. Final validated": "7_final_valid_analytic_sample",
    }
    cohorts = ["Overall (All Platforms)", "Facebook (Arabic)", "Reddit (English)"]
    for row in t1[1:]:
        stage_label = re.sub(r"[*_]", "", row[0])
        matched_stage = next((v for k, v in stage_map.items() if stage_label.startswith(k)), None)
        if not matched_stage:
            continue
        for col_idx, cohort in enumerate(cohorts, start=1):
            exp = prep[(prep["cohort"] == cohort) & (prep["stage"] == matched_stage)].iloc[0]
            exp_cnt = int(exp["count"])
            exp_pct = str(exp["pct_of_raw"])
            cell = row[col_idx].replace("**", "").replace("*", "")
            m = re.search(r"([\d,]+)\s*\(([\d.]+%)\)", cell)
            if not m:
                check(f"Table 1 {matched_stage} / {cohort}", False, f"Unparseable cell: {cell}")
                continue
            got_cnt = int(m.group(1).replace(",", ""))
            got_pct = m.group(2)
            check(
                f"Table 1 {matched_stage} / {cohort}",
                got_cnt == exp_cnt and got_pct == exp_pct,
                f"manuscript={got_cnt} ({got_pct}) vs csv={exp_cnt} ({exp_pct})",
            )

    # 2. Cross-check Table 2 (Disease Counts + Stats)
    t2 = parse_md_table(lines, "Table 2. Cross-Linguistic Disease")
    for row in t2[1:]:
        cname = re.sub(r"[*_]|&nbsp;|↳", "", row[0]).strip()
        d_sub = dis[dis["condition"] == cname]
        s_sub = stats[(stats["domain"] == "Disease Mention (2x2)") & (stats["feature"] == cname)]
        if d_sub.empty or s_sub.empty:
            check(f"Table 2 row lookup {cname}", False, "Not found in CSVs")
            continue
        dr = d_sub.iloc[0]
        sr = s_sub.iloc[0]

        for col_idx, (c_col, p_col, tag) in enumerate(
            [
                ("total_count", "total_pct", "Total"),
                ("arabic_fb_count", "arabic_fb_pct", "AR"),
                ("english_reddit_count", "english_reddit_pct", "EN"),
            ],
            start=1,
        ):
            m = re.search(r"([\d,]+)\s*\(([\d.]+)%\)", row[col_idx])
            exp_c, exp_p = int(dr[c_col]), float(dr[p_col])
            ok = bool(m) and int(m.group(1).replace(",", "")) == exp_c and abs(float(m.group(2)) - exp_p) <= 0.011
            check(f"Table 2 {cname} {tag}", ok, f"manuscript={row[col_idx]} vs csv={exp_c} ({exp_p:.2f}%)")

        # OR & 95% CI
        m_or = re.search(r"([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", row[4])
        ok_or = (
            bool(m_or)
            and abs(float(m_or.group(1)) - float(sr["odds_ratio_ar_vs_en"])) <= 0.011
            and abs(float(m_or.group(2)) - float(sr["or_ci_95_low"])) <= 0.011
            and abs(float(m_or.group(3)) - float(sr["or_ci_95_high"])) <= 0.011
        )
        check(
            f"Table 2 {cname} OR/CI",
            ok_or,
            f"manuscript={row[4]} vs csv={sr['odds_ratio_ar_vs_en']:.2f} [{sr['or_ci_95_low']:.2f}, {sr['or_ci_95_high']:.2f}]",
        )

        # Adjusted p-value
        p_cell = row[5].replace("$", "").strip()
        exp_p = float(sr["p_adj_holm"])
        if "<0.001" in p_cell:
            ok_p = exp_p < 0.001
        else:
            ok_p = abs(float(p_cell) - exp_p) <= 0.0015
        check(f"Table 2 {cname} p_adj", ok_p, f"manuscript={p_cell} vs csv={exp_p:.6g}")

        # Phi effect size
        phi_cell = row[6].replace("$", "").strip()
        exp_phi = float(sr["effect_size_v_or_phi"])
        if "<0.001" in phi_cell:
            ok_phi = exp_phi < 0.001
        else:
            ok_phi = abs(float(phi_cell) - exp_phi) <= 0.0015
        check(f"Table 2 {cname} phi", ok_phi, f"manuscript={phi_cell} vs csv={exp_phi:.4f}")

    # 3. Cross-check Table 3 (Stance Distribution + Omnibus Chi-square)
    t3 = parse_md_table(lines, "Table 3. Commenter Stance")
    stance_name_map = {
        "Agreement / Curiosity / Cultural-Historical Ref.": "Agreement / Curiosity / Cultural-Historical Reference",
        "Personal / Caregiver Anecdotal Experience": "Personal / Caregiver Anecdotal Experience",
        "Healthcare Worker Observation": "Healthcare Worker Observation",
        "Skepticism / Humor": "Skepticism / Humor",
        "Negative / Null Report": "Negative / Null Report",
    }
    for row in t3[1:]:
        label = re.sub(r"[*_]", "", row[0]).strip()
        if label.startswith("Omnibus"):
            omni = stats[stats["domain"] == "Stance (Omnibus 2x5)"].iloc[0]
            m_chi = re.search(r"chi\^2\(\d+\)\s*=\s*([\d.]+)", row[4])
            m_v = re.search(r"V\s*=\s*([\d.]+)", row[6])
            check("Table 3 Omnibus Chi2", bool(m_chi) and abs(float(m_chi.group(1)) - float(omni["statistic"])) <= 0.011, f"row={row[4]} vs {omni['statistic']}")
            check("Table 3 Omnibus Cramer's V", bool(m_v) and abs(float(m_v.group(1)) - float(omni["effect_size_v_or_phi"])) <= 0.0015, f"row={row[6]} vs {omni['effect_size_v_or_phi']}")
            continue
        canon = stance_name_map.get(label, label)
        r_st = st[st["stance"] == canon]
        r_ss = stats[(stats["domain"] == "Stance (2x2)") & (stats["feature"] == canon)]
        if r_st.empty or r_ss.empty:
            check(f"Table 3 lookup {label}", False, "Not found in CSV")
            continue
        dr, sr = r_st.iloc[0], r_ss.iloc[0]
        for col_idx, (c_col, p_col, tag) in enumerate(
            [
                ("total_count", "total_pct", "Total"),
                ("arabic_fb_count", "arabic_fb_pct", "AR"),
                ("english_reddit_count", "english_reddit_pct", "EN"),
            ],
            start=1,
        ):
            m = re.search(r"([\d,]+)\s*\(([\d.]+)%\)", row[col_idx])
            exp_c, exp_p = int(dr[c_col]), float(dr[p_col])
            ok = bool(m) and int(m.group(1).replace(",", "")) == exp_c and abs(float(m.group(2)) - exp_p) <= 0.011
            check(f"Table 3 {canon} {tag}", ok, f"manuscript={row[col_idx]} vs csv={exp_c} ({exp_p:.2f}%)")

        m_or = re.search(r"([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", row[4])
        ok_or = (
            bool(m_or)
            and abs(float(m_or.group(1)) - float(sr["odds_ratio_ar_vs_en"])) <= 0.011
            and abs(float(m_or.group(2)) - float(sr["or_ci_95_low"])) <= 0.011
            and abs(float(m_or.group(3)) - float(sr["or_ci_95_high"])) <= 0.011
        )
        check(f"Table 3 {canon} OR/CI", ok_or, f"manuscript={row[4]} vs csv={sr['odds_ratio_ar_vs_en']} [{sr['or_ci_95_low']}, {sr['or_ci_95_high']}]")

        p_cell = row[5].replace("$", "").strip()
        exp_p = float(sr["p_adj_holm"])
        ok_p = (exp_p < 0.001) if "<0.001" in p_cell else (abs(float(p_cell) - exp_p) <= 0.0015)
        check(f"Table 3 {canon} p_adj", ok_p, f"manuscript={p_cell} vs csv={exp_p:.6g}")

        phi_cell = row[6].replace("$", "").strip()
        ok_phi = abs(float(phi_cell) - float(sr["effect_size_v_or_phi"])) <= 0.0015
        check(f"Table 3 {canon} phi", ok_phi, f"manuscript={phi_cell} vs csv={sr['effect_size_v_or_phi']:.4f}")

    # 3b. Cross-check Table 3b (Parkinson's-Only Sensitivity Analysis) if present
    if TAB_SENS.exists():
        sens = pd.read_csv(TAB_SENS, encoding="utf-8-sig")
        t3b = parse_md_table(lines, "Table 3b.")
        for row in t3b[1:]:
            label = re.sub(r"[*_]", "", row[0]).strip()
            if label.startswith("Omnibus"):
                omni_s = sens[sens["domain"].str.contains("Omnibus")].iloc[0]
                m_chi = re.search(r"chi\^2\(\d+\)\s*=\s*([\d.]+)", row[3])
                m_v = re.search(r"V\s*=\s*([\d.]+)", row[5])
                check("Table 3b Omnibus Chi2", bool(m_chi) and abs(float(m_chi.group(1)) - float(omni_s["statistic"])) <= 0.011, f"row={row[3]} vs {omni_s['statistic']}")
                check("Table 3b Omnibus Cramer's V", bool(m_v) and abs(float(m_v.group(1)) - float(omni_s["effect_size_v_or_phi"])) <= 0.0015, f"row={row[5]} vs {omni_s['effect_size_v_or_phi']}")
                continue
            canon = stance_name_map.get(label, label)
            r_ss = sens[(sens["domain"] == "Parkinson's-Only Stance (2x2)") & (sens["feature"] == canon)]
            if r_ss.empty:
                check(f"Table 3b lookup {label}", False, "Not found in sensitivity CSV")
                continue
            sr = r_ss.iloc[0]
            for col_idx, (c_col, p_col, tag) in enumerate([("ar_count", "ar_pct", "AR"), ("en_count", "en_pct", "EN")], start=1):
                m = re.search(r"([\d,]+)\s*\(([\d.]+)%\)", row[col_idx])
                exp_c, exp_p = int(sr[c_col]), float(sr[p_col])
                ok = bool(m) and int(m.group(1).replace(",", "")) == exp_c and abs(float(m.group(2)) - exp_p) <= 0.011
                check(f"Table 3b {canon} {tag}", ok, f"manuscript={row[col_idx]} vs csv={exp_c} ({exp_p:.2f}%)")
            m_or = re.search(r"([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", row[3])
            ok_or = (
                bool(m_or)
                and abs(float(m_or.group(1)) - float(sr["odds_ratio_ar_vs_en"])) <= 0.011
                and abs(float(m_or.group(2)) - float(sr["or_ci_95_low"])) <= 0.011
                and abs(float(m_or.group(3)) - float(sr["or_ci_95_high"])) <= 0.011
            )
            check(f"Table 3b {canon} OR/CI", ok_or, f"manuscript={row[3]} vs csv={sr['odds_ratio_ar_vs_en']} [{sr['or_ci_95_low']}, {sr['or_ci_95_high']}]")
            p_cell = row[4].replace("$", "").strip()
            exp_p = float(sr["p_adj_holm"])
            ok_p = (exp_p < 0.001) if "<0.001" in p_cell else (abs(float(p_cell) - exp_p) <= 0.0015)
            check(f"Table 3b {canon} p_adj", ok_p, f"manuscript={p_cell} vs csv={exp_p:.6g}")
            phi_cell = row[5].replace("$", "").strip()
            ok_phi = abs(float(phi_cell) - float(sr["effect_size_v_or_phi"])) <= 0.0015
            check(f"Table 3b {canon} phi", ok_phi, f"manuscript={phi_cell} vs csv={sr['effect_size_v_or_phi']:.4f}")

    # 4. Cross-check Table 4 (Bilingual Lexicon AR, EN, Total counts)
    t4 = parse_md_table(lines, "Table 4. Extracted Bilingual Olfactory Descriptor")
    for row in t4[1:]:
        cat = row[0].strip()
        lr = lex[lex["descriptor_category"] == cat]
        if lr.empty:
            check(f"Table 4 lookup {cat}", False, "Category not in bilingual_odor_lexicon.csv")
            continue
        r = lr.iloc[0]
        got_ar, got_en, got_tot = int(row[3]), int(row[4]), int(row[5])
        ok = got_ar == int(r["arabic_fb_freq"]) and got_en == int(r["english_reddit_freq"]) and got_tot == int(r["total_freq"])
        check(
            f"Table 4 {cat}",
            ok,
            f"manuscript=({got_ar},{got_en},{got_tot}) vs csv=({r['arabic_fb_freq']},{r['english_reddit_freq']},{r['total_freq']})",
        )

    # 5. Cross-check key prose statistics in Abstract & Section 3
    # Total multi-label condition mentions (excluding Parkinson's Total double count? Check what manuscript says!)
    total_mentions_excl_pd_total = int(
        dis.loc[dis["condition"] != "Parkinson's (Total)", "total_count"].sum()
    )
    m_sum = re.search(r"Multi-label extraction identified ([\d,]+) condition mentions", text)
    if m_sum:
        got_sum = int(m_sum.group(1).replace(",", ""))
        check(
            "Prose total condition mentions (sum of non-overlapping categories)",
            got_sum == total_mentions_excl_pd_total,
            f"manuscript={got_sum} vs csv sum(excl PD Total)={total_mentions_excl_pd_total}",
        )

    # Check prose scientific notation p-values & headline metrics dynamically
    omni_row = stats[stats["domain"] == "Stance (Omnibus 2x5)"].iloc[0]
    p_sci = f"{float(omni_row['p_value']):.2e}"
    mantissa, exp_str = p_sci.split("e")
    expected_p_tex = f"{mantissa} \\times 10^{{{int(exp_str)}}}"
    check(f"Prose Omnibus p={expected_p_tex}", expected_p_tex in text, f"expected '{expected_p_tex}' from csv={omni_row['p_value']}")
    check("Prose N=1,954 & 42.43%", "1,954" in text and "42.43%" in text, "Check sample size in prose")
    check("Prose 345 redundant same-author (8.43%)", "345" in text and "8.43%" in text, "Check same-author dedup count")

    # 6. Cross-check Table 6 (Human Validation Metrics) if validation_metrics.csv exists
    if TAB_VAL.exists():
        val = pd.read_csv(TAB_VAL, encoding="utf-8-sig")
        t6 = parse_md_table(lines, "Table 6.")
        if not t6:
            t6 = parse_md_table(lines, "Table 7.")
        summary_map = {
            "Overall (AR + EN — Macro Avg.)": ("Overall (AR + EN)", "macro"),
            "Overall (AR + EN — Weighted Avg.)": ("Overall (AR + EN)", "weighted"),
            "Arabic (Facebook — Macro / Weighted)": ("Arabic (Facebook)", "both"),
            "English (Reddit — Macro / Weighted)": ("English (Reddit)", "both"),
        }
        for row in t6[1:]:
            label = re.sub(r"[*_]|&nbsp;|↳", "", row[0]).strip()
            if label in summary_map:
                scope, mode = summary_map[label]
                vr = val[(val["scope"] == scope) & (val["row_type"] == "summary")].iloc[0]
                got_n = int(clean_num(row[1]))
                got_acc = float(clean_num(row[2])) / 100.0
                check(f"Table 6 {label} n", got_n == int(vr["n_evaluated"]), f"{got_n} vs {vr['n_evaluated']}")
                check(f"Table 6 {label} acc", abs(got_acc - float(vr["accuracy"])) <= 0.0006, f"{got_acc} vs {vr['accuracy']}")
                m_k = re.search(r"([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", row[3].replace("**", ""))
                ok_k = (
                    bool(m_k)
                    and abs(float(m_k.group(1)) - float(vr["cohens_kappa"])) <= 0.0011
                    and abs(float(m_k.group(2)) - float(vr["kappa_ci95_low"])) <= 0.0011
                    and abs(float(m_k.group(3)) - float(vr["kappa_ci95_high"])) <= 0.0011
                )
                check(f"Table 6 {label} kappa/CI", ok_k, f"{row[3]} vs {vr['cohens_kappa']} [{vr['kappa_ci95_low']}, {vr['kappa_ci95_high']}]")
                if mode == "macro":
                    check(f"Table 6 {label} macro P/R/F1",
                          abs(float(clean_num(row[5])) - float(vr["macro_precision"])) <= 0.0011
                          and abs(float(clean_num(row[6])) - float(vr["macro_recall"])) <= 0.0011
                          and abs(float(clean_num(row[7])) - float(vr["macro_f1"])) <= 0.0011,
                          f"{row[5:8]} vs ({vr['macro_precision']}, {vr['macro_recall']}, {vr['macro_f1']})")
                elif mode == "weighted":
                    check(f"Table 6 {label} weighted P/R/F1",
                          abs(float(clean_num(row[5])) - float(vr["weighted_precision"])) <= 0.0011
                          and abs(float(clean_num(row[6])) - float(vr["weighted_recall"])) <= 0.0011
                          and abs(float(clean_num(row[7])) - float(vr["weighted_f1"])) <= 0.0011,
                          f"{row[5:8]} vs ({vr['weighted_precision']}, {vr['weighted_recall']}, {vr['weighted_f1']})")
                else:
                    p_m, p_w = [float(x.strip()) for x in row[5].split("/")]
                    r_m, r_w = [float(x.strip()) for x in row[6].split("/")]
                    f_m, f_w = [float(x.strip()) for x in row[7].split("/")]
                    ok_mw = (
                        abs(p_m - float(vr["macro_precision"])) <= 0.0011
                        and abs(p_w - float(vr["weighted_precision"])) <= 0.0011
                        and abs(r_m - float(vr["macro_recall"])) <= 0.0011
                        and abs(r_w - float(vr["weighted_recall"])) <= 0.0011
                        and abs(f_m - float(vr["macro_f1"])) <= 0.0011
                        and abs(f_w - float(vr["weighted_f1"])) <= 0.0011
                    )
                    check(f"Table 6 {label} macro/weighted P/R/F1", ok_mw, f"{row[5:8]}")
            else:
                canon = stance_name_map.get(label, label)
                pc = val[(val["scope"] == "Overall (AR + EN)") & (val["row_type"] == "per_class") & (val["class"] == canon)]
                if pc.empty:
                    check(f"Table 6 per-class lookup {label}", False, "Not found in validation_metrics.csv")
                    continue
                vr = pc.iloc[0]
                ok_pc = (
                    int(clean_num(row[1])) == int(vr["n_evaluated"])
                    and abs(float(clean_num(row[5])) - float(vr["macro_precision"])) <= 0.0011
                    and abs(float(clean_num(row[6])) - float(vr["macro_recall"])) <= 0.0011
                    and abs(float(clean_num(row[7])) - float(vr["macro_f1"])) <= 0.0011
                )
                check(f"Table 6 per-class {canon}", ok_pc, f"{row[1]}, {row[5:8]}")

    # 7. Check for any residual local file paths in prose (excluding markdown image embeds)
    non_img_text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    local_paths = re.findall(r"\./(?:scripts|data|tables|figures)/[^\s`)\]]+", non_img_text)
    check("Zero local file paths in manuscript prose", len(local_paths) == 0, f"Found local paths: {local_paths[:5]}")

    # 8. Check Abstract word count (excluding Keywords line)
    m_abs = re.search(r"^##\s+Abstract\s*\n(.*?)\n\*\*Keywords:", text, flags=re.MULTILINE | re.DOTALL)
    if m_abs:
        abs_plain = re.sub(r"\*\*|\$|`", "", m_abs.group(1))
        abs_words = len(abs_plain.split())
        check("Abstract word count within 260-300", 260 <= abs_words <= 300, f"Abstract word count = {abs_words}")
        print(f"Abstract word count (Background..Conclusions): {abs_words} words")

    return checks_passed, mismatches


def audit_citations(text: str) -> tuple[set[str], set[str], list[str]]:
    """Verify bi-directional alignment between in-text (Author, Year) citations, ## References, and duplicate DOIs."""
    parts = re.split(r"^##\s+References\s*$", text, flags=re.MULTILINE)
    body = parts[0]
    refs_block = parts[1] if len(parts) > 1 else ""

    # Parse reference entries -> canonical keys (FirstAuthorSurname, Year) + duplicate DOI check
    ref_keys: set[str] = set()
    seen_dois: set[str] = set()
    issues: list[str] = []

    for line in refs_block.splitlines():
        s = line.strip()
        if not s:
            continue
        s_clean = re.sub(r"^\d+\.\s*", "", s)
        # Support multi-word, hyphenated, and Unicode accented surnames before first comma
        m_auth = re.match(r"^([^,]+),", s_clean)
        m_year = re.search(r"\((\d{4}[a-z]?)\)", s_clean)
        if m_auth and m_year:
            ref_keys.add(f"{m_auth.group(1).strip()} ({m_year.group(1)})")
        for d in re.findall(r"https?://doi\.org/([^\s]+)", s_clean, flags=re.IGNORECASE):
            dl = d.rstrip(".").lower()
            if dl in seen_dois:
                issues.append(f"[DUPLICATE DOI] Duplicate DOI in References: {d}")
            seen_dois.add(dl)

    # Parse parenthetical in-text citations (handles multi-word, accented & hyphenated surnames)
    surname_pat = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]+(?:\s+(?:do|de|da|van|von|al|el|[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'\-]+)){0,2}"
    seg_re = re.compile(
        rf"({surname_pat})(?:\s+et\s+al\.|\s*&\s*{surname_pat})?,\s*((?:19|20)\d{{2}}[a-z]?)"
    )
    intext_keys: set[str] = set()
    for paren in re.findall(r"\(([^()]*?\b(?:19|20)\d{2}[a-z]?[^()]*?)\)", body):
        for seg in paren.split(";"):
            seg = seg.strip()
            for m in seg_re.finditer(seg):
                intext_keys.add(f"{m.group(1).strip()} ({m.group(2)})")

    missing_in_refs = sorted(intext_keys - ref_keys)
    uncited_in_body = sorted(ref_keys - intext_keys)
    for k in missing_in_refs:
        issues.append(f"[CITATION MISMATCH] In-text citation missing from References: {k}")
    for k in uncited_in_body:
        issues.append(f"[CITATION MISMATCH] Reference entry never cited in body text: {k}")
    return intext_keys, ref_keys, issues


def main() -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 1. Extract [VERIFY_REF] checklist
    checklist = extract_verify_refs(lines)
    OUT_CHECKLIST.parent.mkdir(parents=True, exist_ok=True)
    try:
        with OUT_CHECKLIST.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["line_number", "section", "context_snippet", "ref_topic", "suggested_search_query"],
            )
            writer.writeheader()
            writer.writerows(checklist)
        print(f"Extracted {len(checklist)} [VERIFY_REF] items -> {OUT_CHECKLIST}")
    except PermissionError:
        print(f"Extracted {len(checklist)} [VERIFY_REF] items (NOTE: {OUT_CHECKLIST.name} is locked/open in another app; skipped overwrite).")

    # 2. Programmatic numerical cross-check
    passed, mismatches = audit_manuscript_numbers(text, lines)
    print(f"\n=== MANUSCRIPT NUMERICAL CROSS-CHECK ===")
    print(f"Checks passed: {passed} | Mismatches found: {len(mismatches)}")
    for mm in mismatches:
        print(" ", mm)

    # 3. Bi-directional Citation <-> References Cross-Check
    intext_keys, ref_keys, cit_issues = audit_citations(text)
    print(f"\n=== CITATION <-> REFERENCES CROSS-CHECK ===")
    print(f"Unique in-text citations: {len(intext_keys)} | Reference list entries: {len(ref_keys)} | Issues: {len(cit_issues)}")
    for ci in cit_issues:
        print(" ", ci)


if __name__ == "__main__":
    main()
