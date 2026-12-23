# Infodemiology of Disease-Associated Odors

[![DOI](https://zenodo.org/badge/github/1507804855.svg)](https://doi.org/10.5281/zenodo.25546028)

**Cross-Linguistic Infodemiology of Public and Caregiver-Reported Olfactory Biomarkers of Disease: A Comparative Analysis of Arabic Facebook and English Reddit Discourse**

This repository provides the reproducible computational pipeline, bilingual olfactory descriptor lexicon, coding rubric, aggregated statistical summary tables, and publication-grade figures accompanying our cross-linguistic infodemiology study comparing **Arabic Facebook** and **English Reddit** public discourse on olfactory disease biomarkers.

---

## Study & Corpus Summary

| Metric | Value |
|---|---|
| **Raw Harmonized Corpus** | `N = 4,605` comments across 35 source files (3 Arabic Facebook CSV exports / 2 unique threads; 32 English Reddit JSON archives / 29 unique threads; 31 unique threads overall; `489` deleted/bot entries discarded) |
| **Validated Analytic Sample** | **`n = 1,954`** (`42.43%` retention): **`294`** Arabic Facebook (`57.42%`) and **`1,660`** English Reddit (`40.56%`, 27 retained threads, 20 subreddits, `1,639` unique hashed authors) |
| **Parkinson's-Only Sensitivity Analysis** | **`n = 816`** topic-matched comments (`294` Arabic Facebook across 2 Parkinson's threads vs. `522` English Reddit across 8 Parkinson's/Joy Milne threads; omnibus $\chi^2(4) = 97.63$, $p = 3.14 \times 10^{-20}$, Cramér's $V = 0.346$) |
| **Bilingual NLP Schema** | 9 primary clinical domains (stratifying Parkinson's into explicit vs. implicit-context mentions), 17 Arabic–English olfactory descriptor categories, and 5 mutually exclusive commenter stances |
| **Human Validation (`n = 150`)** | Stratified blind single-rater baseline: Cohen's $\kappa = 0.645$ (Arabic $\kappa = 0.802$, English $\kappa = 0.478$); in-sample post-refinement diagnostics: $\kappa = 0.711$, Accuracy $= 78.67\%$ (Arabic $\kappa = 0.802$, English $\kappa = 0.597$) |

---

## Repository Structure

```text
./
├── scripts/
│   ├── 00_merge_and_harmonize.py        # Ingestion, schema harmonization & ephemeral salted SHA-256 hashing
│   ├── 01_preprocess.py                 # Four-stage PII redaction, deduplication, relevance filter & author dedup
│   ├── 02_analyze.py                    # Bilingual NLP, 17-category lexicon, Chi-square/Fisher tests, sensitivity & figures
│   ├── 03_prepare_validation.py         # Deterministic stratified blind validation sample generator (n = 150)
│   ├── 04_evaluate_kappa.py             # Cohen's kappa (95% CI), Landis-Koch tiers, per-class F1 & confusion matrix
│   ├── 05_audit_manuscript.py           # Programmatic numerical & bi-directional citation audit
│   └── 06_export_docx.py                # Journal-formatted Word (.docx) manuscript exporter
├── tables/                              # Aggregated, de-identified summary tables & rubric only
│   ├── annotation_guidelines.md         # Standardized 5-class human stance coding guidelines
│   ├── bilingual_odor_lexicon.csv       # 17-category Arabic/English olfactory descriptor lexicon & co-occurrences
│   ├── cross_linguistic_stats.csv       # Omnibus & 2x2 Chi-square/Fisher tests, ORs, 95% CIs, Holm-Bonferroni p
│   ├── dataset_inventory.csv            # Thread-level raw provenance inventory (no user-level data)
│   ├── disease_counts.csv               # Multi-label clinical condition prevalence (AR vs. EN)
│   ├── preprocessing_summary.csv        # Auditable four-stage filtering funnel summary
│   ├── sensitivity_parkinsons_only.csv  # Parkinson's-only topic-matched sensitivity analysis (n = 816)
│   ├── stance_distribution.csv          # Commenter stance distribution across platforms
│   └── validation_metrics.csv           # Overall and language-disaggregated validation metrics
├── figures/                             # 300 DPI publication-ready figures
│   ├── fig1_disease_comparison_ar_vs_en.png
│   ├── fig2_stance_comparison.png
│   ├── fig3_bilingual_descriptor_heatmap.png
│   └── fig4_validation_confusion_matrix.png
├── requirements.txt                     # Python package dependencies
├── LICENSE                              # MIT License
└── README.md
```

---

## Privacy & Ethics Statement (Why Raw Comments Are Withheld)

To uphold user privacy, platform terms of service, and digital-health research ethics guidelines, **no raw or processed user-level social media comments, usernames, raw exports, or user-level human validation sheets are included in this public repository.**

- During local ingestion (`scripts/00_merge_and_harmonize.py`), Reddit author handles are hashed strictly in volatile RAM using a per-run 256-bit random cryptographic salt (`SHA-256`, truncated to 12 hex characters) and immediately discarded without ever writing usernames or salts to disk.
- Embedded user mentions, handles, phone numbers, URLs, and personal names are systematically redacted to `[USER]` (`scripts/01_preprocess.py`).
- Only reproducible analysis code, the bilingual lexicon/rubric, aggregated summary tables, and rendered figures are publicly shared. De-identified analytic derivatives may be shared with qualified researchers upon reasonable request.

---

## Reproduction Instructions

```bash
# 1. Create a virtual environment and install dependencies
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt

# 2. Place authorized local raw source files under ./data/raw/ and run the pipeline
python scripts/00_merge_and_harmonize.py
python scripts/01_preprocess.py
python scripts/02_analyze.py

# 3. Optional: generate stratified blind validation sheet & evaluate Cohen's kappa
python scripts/03_prepare_validation.py
# (After completing manual blind coding in ./tables/human_validation_sample.csv)
python scripts/04_evaluate_kappa.py
```

---

## Citation

If you use this code, bilingual olfactory descriptor lexicon, or aggregated summary tables, please cite the permanent Zenodo archive (v1.0.0: [https://doi.org/10.5281/zenodo.25546029](https://doi.org/10.5281/zenodo.25546029)) and accompanying manuscript:

```bibtex
@software{alshraideh2026olfactory_code,
  author    = {Alshraideh, Ihssan},
  title     = {Infodemiology of Disease-Associated Odors: Reproducible Bilingual NLP Pipeline, Lexicon, and Aggregated Tables},
  version   = {v1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25546029},
  url       = {https://doi.org/10.5281/zenodo.25546029}
}

@article{alshraideh2026olfactory,
  author  = {Alshraideh, Ihssan},
  title   = {Cross-Linguistic Infodemiology of Public and Caregiver-Reported Olfactory Biomarkers of Disease: A Comparative Analysis of Arabic Facebook and English Reddit Discourse},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
