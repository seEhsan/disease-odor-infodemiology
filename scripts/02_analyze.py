#!/usr/bin/env python3
"""
Step 3: Cross-Linguistic NLP, Bilingual Olfactory Lexicon, Statistical Testing & Figures.

Analyzes ./data/processed/cleaned_comments.csv across Arabic (Facebook) and English (Reddit):
  1. Multi-label disease extraction (with explicit vs. implicit Parkinson's separation)
  2. Bilingual olfactory descriptor lexicon mapped to linked diseases
  3. Primary stance & experience classification (5 categories)
  4. Q1 statistical testing (Chi-square / Fisher's exact, Odds Ratios, 95% CIs,
     Cramer's V / Phi, Holm-Bonferroni adjusted p-values)
  5. Three 300 DPI publication-ready figures in ./figures/

Outputs:
  - ./data/processed/annotated_comments.csv
  - ./tables/disease_counts.csv
  - ./tables/stance_distribution.csv
  - ./tables/bilingual_odor_lexicon.csv
  - ./tables/cross_linguistic_stats.csv
  - ./figures/fig1_disease_comparison_ar_vs_en.png
  - ./figures/fig2_stance_comparison.png
  - ./figures/fig3_bilingual_descriptor_heatmap.png
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency, fisher_exact

ROOT = Path(__file__).resolve().parent.parent
IN_CLEAN = ROOT / "data" / "processed" / "cleaned_comments.csv"
OUT_ANNOTATED = ROOT / "data" / "processed" / "annotated_comments.csv"
OUT_DISEASE = ROOT / "tables" / "disease_counts.csv"
OUT_STANCE = ROOT / "tables" / "stance_distribution.csv"
OUT_LEXICON = ROOT / "tables" / "bilingual_odor_lexicon.csv"
OUT_STATS = ROOT / "tables" / "cross_linguistic_stats.csv"
OUT_SENSITIVITY = ROOT / "tables" / "sensitivity_parkinsons_only.csv"
FIG_DIR = ROOT / "figures"

# Threads whose topic is explicitly Parkinson's / Joy Milne
PARKINSON_THREAD_IDS = {
    "FB_P01",
    "FB_P02",
    "RD_1dh7am7",
    "RD_1qvz48i",
    "RD_1qz88dp",
    "RD_1qzdpua",
    "RD_aty9ww",
    "RD_gdybmm",
    "RD_hnse9s",
    "RD_v34ul5",
}

# ---------------------------------------------------------------------------
# 1. Multi-Label Disease Extraction Patterns (AR + EN)
# ---------------------------------------------------------------------------
DISEASE_PATTERNS: dict[str, tuple[re.Pattern, re.Pattern]] = {
    "Parkinson's (Explicit)": (
        re.compile(
            r"(باركنسون|باركينسون|بركنسون|بانكينسون|باركيسون|باركسون|باركيلسون|بارنكسون|بركينسون|"
            r"ال?رعاش|الشلل\s*الرعاش|levomede|entacapone|perillaldehyde|\bdbs\b)",
            re.IGNORECASE,
        ),
        re.compile(r"\b(parkinson'?s?|parkinsons?|levodopa|carbidopa|perillaldehyde)\b", re.IGNORECASE),
    ),
    "Cancer": (
        re.compile(
            r"(سرطان|كانسر|كنسور|كنسار|لوكيميا|ورم|اورام|الخبيث|المرض\s*الخبيث|strålbehandling)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(cancer\w*|tumou?r\w*|leukemia|lymphoma|melanoma|carcinoma|sarcoma|"
            r"malignan\w*|metastat\w*|chemo(?:therapy)?|oncolog\w*|colorectal|glioblastoma|"
            r"mesothelioma|myeloma|basal\s+cell)\b",
            re.IGNORECASE,
        ),
    ),
    "End-of-Life / Death Odor": (
        re.compile(
            r"(رايحه\s*الموت|ريحه\s*الموت|للموت\s*(?:ايضا\s*)?رايحه|للموت\s*ريحه|الموت\s*له\s*رايحه|"
            r"الموت\s*عندو\s*رايحه|قرب\s*الموت|احتضار|فراش\s*الموت|تصارع\s*الموت|قبل\s*الوفاه|"
            r"قبل\s*وفاته|رايح\s*يموت|حد\s*هيموت|قبل\s*ان\s*يتوفي|دم\s*الموتي|لبعض\s*الموتي|لبعص\s*الموتي|"
            r"اخر\s*ايامه|قبل\s*موته)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(smell\s+of\s+death|death\s+smell|death\s+odor|smell\s+death|smelled\s+death|"
            r"actively\s+dying|dying\s+(?:person|people|patients?|odor|smell)|end[- ]of[- ]life|"
            r"hospice|palliative|about\s+to\s+die|before\s+(?:they|he|she|someone)\s+die[ds]?|"
            r"passed\s+away|before\s+(?:their|his|her)\s+death|morgue|corpse|cadaver|"
            r"decompos\w+|necrot\w+|necrosis|gangren\w*|dead\s+(?:tissue|bowel|gut|flesh))\b",
            re.IGNORECASE,
        ),
    ),
    "Infections / Flu / COVID-19": (
        re.compile(
            r"(انفلونزا|التهاب|زكام|دور\s*برد|برد|نشله|كورونا|كرونا|كوفيد|كوڤيد|فيروس|فيرهس|قيح|مناعه)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(infect\w*|flu|influenza|common\s+cold|bad\s+cold|strep(?:\s+throat)?|"
            r"sore\s+throat|tonsil\w*|sinus(?:itis)?|pneumonia|bronchitis|covid(?:[- ]?19)?|"
            r"coronavirus|post[- ]viral|viral|virus|uti|urinary\s+tract|sepsis|septic|"
            r"c\.?\s*diff(?:icile)?|clostridium|pseudomonas|mrsa|staph|abscess|pus|purulent|"
            r"yeast\s+infection|thrush|candida|fungal|bacterial\s+vaginosis|\bbv\b|ear\s+infection|"
            r"cellulitis|fournier|norovirus|stomach\s+bug|rsv|tuberculosis|tb\b|typhoid|cholera|diphtheria)\b",
            re.IGNORECASE,
        ),
    ),
    "Diabetes": (
        re.compile(
            r"(سكري|مرض\s*السكر|مريض\s*سكر|مرضي\s*السكر|ارتفاع\s*السكر|سكرك\s*عالي|"
            r"السكر\s*الحامض|السكر\s*عنده|عندو\s*سكر|اسيتون\s*ف\s*النفس)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(diabet\w*|\bdka\b|ketoacidosis|ketone\w*|ketosis|blood\s+sugar|"
            r"hyperglycemi\w*|hypoglycemi\w*|insulin|type\s*[12]\s+diabet\w*)\b",
            re.IGNORECASE,
        ),
    ),
    "Kidney / Liver Disease": (
        re.compile(
            r"(كلي|كلوي|قصور\s*كلوي|انحباس\s*في\s*البول|كبد|صفاير|hepatite|امونيا\s*في\s*الدم|وظايف\s*الكبد)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(kidney\w*|renal|uremi\w*|dialysis|liver|hepatic|cirrhosis|hepatitis|"
            r"jaundice|fetor\s+hepaticus|ammonia\s+in\s+(?:the\s+)?blood|esrd|aki\b|ckd\b)\b",
            re.IGNORECASE,
        ),
    ),
    "Alzheimer's / Dementia": (
        re.compile(r"(زهايمر|خرف)", re.IGNORECASE),
        re.compile(r"\b(alzheimer'?s?|dementia|lewy\s+body|memory\s+care|neurodegenerat\w*)\b", re.IGNORECASE),
    ),
    "Schizophrenia / Psychiatric": (
        re.compile(r"(فصام|انفصام|ذهاني|وسواس|انهيار\s*عصبي|توحد|حاله\s*نفسيه|امراض\s*نفسيه)", re.IGNORECASE),
        re.compile(
            r"\b(schizophreni\w*|psychos\w*|psychot\w*|psychiatr\w*|bipolar|mental\s+illness|"
            r"autis\w*|depression|depressed|anxiety|panic\s+attack|ocd|ptsd|manic|mania)\b",
            re.IGNORECASE,
        ),
    ),
    "Other / General Illness": (
        re.compile(
            r"(كرون|امعاء|معده|جهاز\s*الهضمي|ربو|رئه|غده|شرايين|قسطره|قلب|صرع|فروج|مناطق\s*حساسه|"
            r"هرمونات|رايحه\s*المرض|ريحه\s*المرض|ريحه\s*لمرض|ريحه\s*تعب|لكل\s*مرض\s*رايحه|"
            r"بعض\s*الامراض|امراض\s*مختلفه|رايحه\s*مرض|sign\s+of\s+illness)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(gi\s+bleed|melena|melaena|bowel\s+obstruction|crohn'?s?|ibd|celiac|"
            r"asthma|copd|thyroid|hormon\w*|cardiac|heart\s+failure|stroke|epilep\w*|seizure|"
            r"autoimmune|lupus|ms\b|multiple\s+sclerosis|pressure\s+ulcer|bed\s*sore|wound|"
            r"anosmi\w*|parosmi\w*|hyposmi\w*|phantosmi\w*|smell\s+sick|sick\s+smell|"
            r"illness(?:es)?|disease(?:s)?|getting\s+sick)\b",
            re.IGNORECASE,
        ),
    ),
}

# Implicit Parkinson's reference check (only on Parkinson's threads when not explicitly naming PD or another disease)
AR_IMPLICIT_PD_RE = re.compile(
    r"(هذا\s*المرض|هدا\s*المرض|بهذا\s*المرض|هالمرض|جوي|سيده\s*اوروبيه|السيده|"
    r"المقال|القصه|والدي|والدتي|امي|ابي|زوجي|بابا|ماما|مريض|المريض|مريضي|"
    r"ريحته|رايحته|رايحتهم|مسك|مافي\s*ريح|مفي\s*ريح|لا\s*توجد\s*اي\s*رايحه|"
    r"كذب|غير\s*صحيح|ليس\s*صحيح|من\s*الدواء|نظافه|الوضوء)",
    re.IGNORECASE,
)
EN_IMPLICIT_PD_RE = re.compile(
    r"\b(joy\s+milne|her\s+husband|t[- ]?shirt|super[- ]?smeller|she\s+(?:could\s+)?smell|"
    r"musky|woody|sebum|this\s+disease|the\s+disease|12\s+out\s+of\s+12|11\s+out\s+of\s+12|"
    r"8\s+months\s+later|months\s+later|the\s+control|control\s+group)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Bilingual Olfactory Descriptor Lexicon
# ---------------------------------------------------------------------------
DESCRIPTORS: list[dict[str, Any]] = [
    {
        "category": "Sweet / Fruity / Acetone",
        "ar_terms": "حلوة / فواكه / تفاح / أسيتون",
        "ar_translit": "Hulwa / Tuffah / Asitun",
        "en_terms": "sweet, sickly sweet, syrupy, fruity, apple, acetone, ketone",
        "ar_re": re.compile(r"(حلوه|فواكه|فاكهه|تفاح|اسيتون)", re.IGNORECASE),
        "en_re": re.compile(r"\b(sickly\s+sweet|cloyingly\s+sweet|sweetish|sweet|syrupy|fruity|fruit|apple|apples|acetone|ketone|nail\s+polish|pear\s+drops|candy|maple\s+syrup|sugary)\b", re.IGNORECASE),
    },
    {
        "category": "Rotting / Putrid / Necrotic / Foul",
        "ar_terms": "كريهة / نتنة / خايبة / قيح / مزعجة",
        "ar_translit": "Kariha / Natina / Qayh",
        "en_terms": "rotting, rotten, decay, putrid, foul, necrotic, rancid",
        "ar_re": re.compile(r"(كريه|نتن|نثن|خايب|قيح|مزعجه)", re.IGNORECASE),
        "en_re": re.compile(r"\b(rot\w*|decay\w*|decompos\w*|putrid|foul|rancid|necrot\w*|fetid|vile|horrid|nauseating|gag\w*|pus|dead\s+(?:animal|rat|mouse|flesh|meat)|gangren\w*)\b", re.IGNORECASE),
    },
    {
        "category": "Strange / Distinct / Unfamiliar",
        "ar_terms": "غريبة / مميزة / مختلفة / خاصة",
        "ar_translit": "Ghariba / Mumayyaza",
        "en_terms": "strange, weird, distinct, unique, unusual, indescribable",
        "ar_re": re.compile(r"(غريب|مميز|مختلف|خاصه|غير\s*عاديه)", re.IGNORECASE),
        "en_re": re.compile(r"\b(strange|weird|distinct(?:ive)?|unique|unusual|odd|peculiar|unfamiliar|indescribable|hard\s+to\s+describe|specific\s+smell)\b", re.IGNORECASE),
    },
    {
        "category": "Musky / Ambergris",
        "ar_terms": "مسك / مسكية / عنبر",
        "ar_translit": "Misk / Anbar",
        "en_terms": "musk, musky",
        "ar_re": re.compile(r"(مسك|عنبر)", re.IGNORECASE),
        "en_re": re.compile(r"\b(musk\w*)\b", re.IGNORECASE),
    },
    {
        "category": "Musty / Moldy / Stale",
        "ar_terms": "عفن / متعفن / مخبأ / قش مبلول",
        "ar_translit": "Afan / Qash Mablul",
        "en_terms": "musty, moldy, mildew, stale, damp, old-person smell",
        "ar_re": re.compile(r"(عفن|متعفن|مخيا|مخبا|قش\s*مبلول)", re.IGNORECASE),
        "en_re": re.compile(r"\b(musty|moldy|mouldy|mildew|stale|damp|old\s+(?:people|person|age|laundry|book)|nonenal|wet\s+(?:hay|cardboard|dog))\b", re.IGNORECASE),
    },
    {
        "category": "Metallic / Iron / Copper / Blood",
        "ar_terms": "دم / حديد / معدني",
        "ar_translit": "Dam / Ma'dani",
        "en_terms": "metallic, metal, iron, copper, pennies, blood",
        "ar_re": re.compile(r"(معدني|حديد|رايحه\s*دم|راحه\s*دم)", re.IGNORECASE),
        "en_re": re.compile(r"\b(metallic|metal|iron|copper|penn(?:y|ies)|bloody|smell\s+of\s+blood|smells?\s+like\s+blood|old\s+blood|digested\s+blood)\b", re.IGNORECASE),
    },
    {
        "category": "Chemical / Ammonia / Urine / Bleach",
        "ar_terms": "أمونيا / نشادر / رائحة البول",
        "ar_translit": "Amunya / Nashadir / Bawl",
        "en_terms": "ammonia, urine, bleach, chemical, chlorine",
        "ar_re": re.compile(r"(امونيا|نشادر|رايحه\s*بول|راءحه\s*بول|رايحه\s*الجسم\s*والبول)", re.IGNORECASE),
        "en_re": re.compile(r"\b(ammonia|urine|urinary|cat\s+pee|piss|bleach|chemical\w*|chlorine|disinfectant|antiseptic|formaldehyde|sterile|hospital\s+smell)\b", re.IGNORECASE),
    },
    {
        "category": "Sour / Vinegar / Acidic / Yeasty",
        "ar_terms": "حامض / متحمضة / خل / أسيتيك / بيحمض",
        "ar_translit": "Hamid / Khall / Asitik",
        "en_terms": "sour, vinegar, acidic, yeasty, fermented, sourdough",
        "ar_re": re.compile(r"(حامض|متحمض|خل\b|استيك|بيحمض)", re.IGNORECASE),
        "en_re": re.compile(r"\b(sour|vinegar|acidic|acid|acetic|yeast\w*|ferment\w*|sourdough|bread|spoiled\s+milk|curdled|chees\w*)\b", re.IGNORECASE),
    },
    {
        "category": "Altered Breath / Halitosis",
        "ar_terms": "رائحة النفس / الفم / أنفاس",
        "ar_translit": "Nafas / Fam",
        "en_terms": "breath, bad breath, halitosis, mouth odor",
        "ar_re": re.compile(r"(رايحه\s*(?:ال)?نفس|ريحه\s*(?:ال)?نفس|رايحه\s*(?:ال)?فم|انفاس|ف\s*النفس|بالفم|في\s*الفم)", re.IGNORECASE),
        "en_re": re.compile(r"\b(breath|halitosis|mouth\s+odor|oral\s+odor)\b", re.IGNORECASE),
    },
    {
        "category": "Altered Sweat / Body Odor",
        "ar_terms": "عرق / صنان / تعرق",
        "ar_translit": "Araq / Sunan",
        "en_terms": "sweat, sweaty, body odor, BO, armpit",
        "ar_re": re.compile(r"(عرق|صنان|تعرق|يتعرق|ابط)", re.IGNORECASE),
        "en_re": re.compile(r"\b(sweat\w*|body\s+odou?r|\bb\.?o\.?\b|armpit|perspir\w*)\b", re.IGNORECASE),
    },
    {
        "category": "Oily / Sebum / Greasy",
        "ar_terms": "دهني / دهنية / زيتي / زيوت الجلد",
        "ar_translit": "Duhni / Zayti",
        "en_terms": "oily, greasy, sebum, waxy, fatty",
        "ar_re": re.compile(r"(دهني|زيتي|زيوت\s*الجلد|افرازات\s*دهنيه)", re.IGNORECASE),
        "en_re": re.compile(r"\b(oily|greasy|sebum|waxy|fatty|oil\s+on\s+skin)\b", re.IGNORECASE),
    },
    {
        "category": "Woody / Earthy / Soil",
        "ar_terms": "تراب / تراب عند المطر",
        "ar_translit": "Turab al-Matar",
        "en_terms": "woody, earthy, dirt, soil, wet earth",
        "ar_re": re.compile(r"(تراب|خشبي|خشب)", re.IGNORECASE),
        "en_re": re.compile(r"\b(woody|woodsy|earthy|earth|dirt|soil|petrichor|wet\s+dirt)\b", re.IGNORECASE),
    },
    {
        "category": "Burnt / Tar / Smoke / Rubber",
        "ar_terms": "حرق / شويط دواليب / قطران / بنزين",
        "ar_translit": "Harq / Qatran / Shwait",
        "en_terms": "burnt, burning, smoke, tar, rubber, gasoline",
        "ar_re": re.compile(r"(حرق|شويط|قطران|بنزين)", re.IGNORECASE),
        "en_re": re.compile(r"\b(burnt|burning|smoke|smoky|tar|rubber|gasoline|petrol|ash|charred|toast|electrical\s+burn)\b", re.IGNORECASE),
    },
    {
        "category": "Medication / Chemo Odor",
        "ar_terms": "أدوية / دواء",
        "ar_translit": "Adwiya / Dawa",
        "en_terms": "chemo smell, medication odor, medicinal, drug/radiation smell",
        "ar_re": re.compile(r"(من\s*الدواء|من\s*الدوا|بسبب\s*الادويه|للادويه\s*رايحه|ادويه)", re.IGNORECASE),
        "en_re": re.compile(
            r"\b(medicinal|medicine\s+smell|medication\s+(?:smell|odor)|meds\s+smell|"
            r"chemo(?:therapy)?\s+(?:smell|odor|sweat|breath)|smell\w*\s+(?:like\s+|of\s+|from\s+)?(?:the\s+)?(?:chemo|chemotherapy|medication|meds|radiation|drugs)|"
            r"drug\s+smell|pharmacy\s+smell)\b",
            re.IGNORECASE,
        ),
    },
    {
        "category": "Fishy / Sulfur / Garlic / Onion",
        "ar_terms": "سمك / ثوم / بصل",
        "ar_translit": "Samak / Thum / Basal",
        "en_terms": "fishy, fish, sulfur, rotten eggs, garlic, onion",
        "ar_re": re.compile(r"(سمك|ثوم|بصل)", re.IGNORECASE),
        "en_re": re.compile(r"\b(fishy|fish|sulfur|sulphur|rotten\s+egg|garlic|onion|onions|skunk|cabbage)\b", re.IGNORECASE),
    },
    {
        "category": "Pleasant / Fragrant / Floral",
        "ar_terms": "زكية / طيبة / هايلة / عطر ورد",
        "ar_translit": "Zakiyya / Tayyiba",
        "en_terms": "pleasant, fragrant, floral, flower, perfume-like",
        "ar_re": re.compile(r"(زكيه|طيبه|هايله|عطر\s*ورد|تعطر)", re.IGNORECASE),
        "en_re": re.compile(r"\b(pleasant|fragrant|floral|flowers?|perfume|nice\s+smell|good\s+smell|grape|tortilla|corn\s+chips|fritos)\b", re.IGNORECASE),
    },
    {
        "category": "Alcohol / Solvent",
        "ar_terms": "كحول",
        "ar_translit": "Kuhul",
        "en_terms": "alcohol, alcoholic, ethanol, rubbing alcohol",
        "ar_re": re.compile(r"(كحول)", re.IGNORECASE),
        "en_re": re.compile(r"\b(alcohol\w*|ethanol|booze|rubbing\s+alcohol|solvent)\b", re.IGNORECASE),
    },
]

# ---------------------------------------------------------------------------
# 3. Stance & Experience Classification Patterns
# ---------------------------------------------------------------------------
AR_HCW_RE = re.compile(r"(موظفه\s*في\s*مستشفي|ممرض|طبيب\s*انا|دكتور\s*انا|اعمل\s*في\s*مستشفي|بالمستشفي\s*كنت\s*اعمل)", re.IGNORECASE)
EN_HCW_RE = re.compile(
    r"\b(i'?m\s+a\s+(?:nurse|rn|doctor|physician|md|do|pa|np|emt|paramedic|cna|hospice|med\s+student|resident|surgeon|dentist|ent|oncologist|pharmacist|vet|caregiver\s+at|pathologist|tech|phlebotomist)|"
    r"as\s+a\s+(?:nurse|rn|doctor|physician|hcw|hospice|icu|er|med\s+student|clinician|ent|surgeon|pathologist|dentist)|"
    r"i\s+(?:work|worked)\s+(?:in|at|as)\s+(?:a\s+)?(?:hospital|hospice|nursing|icu|er|ed|oncology|clinic|morgue|memory\s+care|nursing\s+home|healthcare|the\s+medical\s+field|an\s+er|the\s+icu)|"
    r"(?:nurse|nursing|doctor|physician|ent|resident|med\s+student)\s+here|"
    r"my\s+patients|in\s+my\s+patients|with\s+my\s+patients|on\s+my\s+unit|during\s+residency|in\s+med\s+school|in\s+nursing\s+school|"
    r"i\s+treat\s+patients|i\s+do\s+the\s+prp|hospital\s+staff|healthcare\s+worker)\b",
    re.IGNORECASE,
)

AR_NULL_RE = re.compile(
    r"(مفيش\s*ولا\s*راءحه|مفيش\s*ريحه|مافي\s*ريح|مفي\s*ريح|لا\s*توجد\s*اي\s*رايحه|لا\s*يوجد\s*اي\s*رايحه|"
    r"لم\s*تتغير\s*رايحتها|ما\s*كانش\s*عندو\s*حتي\s*رايحه|ما\s*كان\s*حتي\s*ريحه|وما\s*كان\s*حتي\s*ريحه|"
    r"لا\s*توجد\s*في\s*حتي\s*رايحه|لاتوجد\s*في\s*حتي\s*رايحه|ما\s*في\s*رايحه|لا\s*توجد\s*ملاحضه|"
    r"ماكو\s*اي\s*ريحه|ليس\s*لدي\s*رايحه|ليس\s*لدي\s*راءحه|ماما\s*مافيها\s*حتي\s*رايحه|"
    r"ولا\s*فيها\s*اي\s*رايحه|لم\s*اشم\s*منهم\s*رايحه|لا\s*تشكوا\s*من\s*هذا\s*العارض|"
    r"ما\s*الو\s*ريحه\s*مميزه|aucune\s*odeurs|ريحته\s*هايله|ريحتها\s*هايله|عادي\s*طبيعي\s*جدا|"
    r"لا\s*ابدا\s*طبيعي|لا\s*عادي|مش\s*دايما|ماشي\s*دايما|لا\s*زوجي\s*عندو\s*اكثر|"
    r"مكانش\s*قاع\s*ريحه\s*فيه|عمري\s*لا\s*شميت\s*فيها\s*ريحه\s*خايبه)",
    re.IGNORECASE,
)
EN_ANOSMIA_DYSFUNCTION_RE = re.compile(
    r"\b(anosmi\w*|hyposmi\w*|parosmi\w*|phantosmi\w*|"
    r"lost\s+(?:my|his|her|their)\s+(?:sense\s+of\s+)?smell|"
    r"loss\s+of\s+smell|no\s+sense\s+of\s+smell|"
    r"(?:i|we)\s+(?:can'?t|cannot|couldn'?t)\s+smell\b)\b",
    re.IGNORECASE,
)

EN_POSITIVE_ODOR_EXP_RE = re.compile(
    r"\b(i\s+(?:also\s+)?(?:can\s+smell|smelled|smelt|could\s+smell|noticed)\s+(?:a|an|the|it|things|that|this|weird|strange|sweet|distinct|cancer|parkinson|death|sick|illness)|"
    r"my\s+(?:husband|wife|mom|mother|dad|father|partner|child|son|daughter)\s+(?:definitely\s+)?(?:has|had|can\s+smell)\s+(?:a\s+)?(?:different|weird|strange|distinct|sweet|the\s+smell)|"
    r"there'?s\s+(?:definitely\s+)?an?\s+(?:weird|strange|disgusting|distinct|sweet|foul)?\s*(?:smell|odor|odour))\b",
    re.IGNORECASE,
)

EN_NULL_RE = re.compile(
    r"\b((?:he|she|they|my\s+\w+|i|it)\s+(?:didn'?t\s+have|had\s+no|has\s+no|have\s+no|doesn'?t\s+have)\s+(?:a\s+|any\s+)?(?:distinct|weird|strange|particular|unusual|special|noticeable|bad)?\s*(?:smell|odor|odour|scent)|"
    r"(?:he|she|they|it|my\s+\w+)\s+(?:doesn'?t|didn'?t)\s+smell\s+(?:like\s+anything|different|weird|strange|unusual|bad)|"
    r"(?:i|we|my\s+\w+)\s+(?:never\s+(?:smelled|noticed)|didn'?t\s+(?:smell|notice)|haven'?t\s+(?:smelled|noticed))\s+(?:any|a)\s+(?:distinct|weird|strange|unusual|particular|specific|different|disease|cancer|parkinson)?\s*(?:smell|odor|odour|scent)(?:\s+(?:on|from)\s+(?:him|her|them|my\s+\w+))?|"
    r"(?:i|we)\s+never\s+smelled\s+anything\s+(?:on|from)\s+(?:him|her|them|my\s+\w+)|"
    r"(?:he|she|they|my\s+\w+)\s+smelled?\s+(?:completely\s+)?normal(?!\s+again)|"
    r"none\s+of\s+(?:them|my\s+patients)\s+smelled|"
    r"no\s+(?:distinct|weird|strange|unusual|noticeable)\s+(?:smell|odor|odour|scent)(?:\s+(?:at\s+all|on\s+(?:him|her|them|me|my\s+\w+)))?)\b",
    re.IGNORECASE,
)

AR_SKEPTIC_HUMOR_RE = re.compile(
    r"(كذب|كدب|هبد|هراء|مسخره|سخافه|عبيط|هبل|تخلف|غير\s*صحيح|ليس\s*صحيح|لا\s*صحه|لا\s*خطا|"
    r"لا\s*علاقه|مالو\s*علاقه|ماكو\s*هيج|مو\s*صح|لا\s*ابدا\s*مستحيل|مقال\s*مكذوب|دعايه\s*كاذبه|"
    r"كلام\s*فارغ|حكي\s*فاضي|بتاتا|n'importe\s*quoi|هانيبال\s*ليكتر|مصحه\s*عقليه|مستشفي\s*المجانين|"
    r"مهبوله|شما+مين|فيلم\s*رعب|يقرون\s*الطالع|قعدتوا\s*اتشموا|هههه|شو\s*هالانف|قصدهم\s*رايحه\s*سمك|"
    r"مصنعي\s*العطور|ليس\s*له\s*اي\s*لازمه|فشو\s*الميزه|عيب\s*هذا\s*الكلام|احترموا\s*مرضاكم|"
    r"حذار\s*مما\s*تكتبون|مغلطينك|كفاكم\s*استهزاء|البله\s*والسفاهه|شنو\s*الفايده)",
    re.IGNORECASE,
)
EN_SKEPTIC_HUMOR_RE = re.compile(
    r"\b(bullshit|\bbs\b|fake|nonsense|pseudoscience|placebo|confirmation\s+bias|coincidence|"
    r"skeptic\w*|(?<!no\sreason\sto\s)(?<!don't\s)(?<!never\s)doubt\s+(?:it|this|that)|calling\s+bs|load\s+of\s+crap|hogwash|snake\s+oil|"
    r"psychosomatic|in\s+your\s+head|imagined|imagining|making\s+it\s+up|anecdotal\s+nonsense|"
    r"giver\s+of\s+parkinson|injected\s+him|bossfight|supervillain|villain\s+origin|"
    r"lmao|lmfao|haha+|hahaha|joke|joking|funny|hilarious|imagine\s+her\s+sniffing|"
    r"she\s+gave\s+him\s+parkinson|cursed\s+him|plot\s+twist|come\s+smell\s+me)\b",
    re.IGNORECASE,
)

AR_PERSONAL_EXP_RE = re.compile(
    r"(والدي|والدتي|امي|ابي|زوجي|زوجتي|اختي|اخي|ابني|ابنتي|ولادي|اولادي|بابايا|بابا|ماما|"
    r"جده|جدتي|جارتنا|صاحبتي|صاحبه\s*عندي|صديقه|صديقتي|حماتي|قريبي|عائلتي|عيلتي|"
    r"شممت|شميت|سميت|انا\s*بشم|انا\s*اشم|اني\s*اميز|انا\s*اعرف\s*رايحه|انا\s*عن\s*نفسي\s*نشم|"
    r"كنت\s*نشم|كنت\s*اشم|كنت\s*اعرف|بشم\s*ريحه|نشم\s*ريحه|اشم\s*رايحه|اشتم\s*النشله|"
    r"من\s*يوم\s*كورونا\s*وانا|فاقد\w*\s*(?:ال)?حاسه|حاسه\s*الشم\s*عندي|عندي\s*حاسه\s*الشم|"
    r"مابشم|ماعندي\s*شم|عمليه\s*استيصال\s*ورم|عندي\s*صاحبي|عندي\s*هذا\s*الموضوع|"
    r"في\s*شغلي\s*القديم|عن\s*تجربه|امراه\s*رايحتها\s*غريبه|انا\s*اج\w*\s*اغلب\s*الايام|"
    r"ياربي\s*طيب\s*انا\s*ريحتي)",
    re.IGNORECASE,
)
EN_PERSONAL_EXP_RE = re.compile(
    r"\b(my\s+(?:mom|mother|dad|father|husband|wife|partner|spouse|son|daughter|kid|kids|child|"
    r"children|brother|sister|grandma|grandmother|grandpa|grandfather|aunt|uncle|friend|coworker|"
    r"boss|dog|cat|family|ex|boyfriend|girlfriend|fiance|neighbor)|"
    r"i\s+(?:can\s+smell|smelled|smelt|noticed|could\s+smell|always\s+smell|started\s+smelling|"
    r"had\s+(?:\w+\s+)?(?:cancer|c[- ]?diff|tumor|tumour|covid|flu|strep|sepsis|uti|infection|sinusitis)|"
    r"have\s+(?:\w+\s+)?(?:cancer|tumor|tumour|anosmia|parosmia|hyposmia|parkinson|diabetes|dementia|infection)|"
    r"lost\s+my\s+(?:sense\s+of\s+)?smell|was\s+diagnosed|got\s+diagnosed|"
    r"went\s+through\s+chemo|remember\s+the\s+smell|know\s+that\s+smell|experience[ds]?\s+this)|"
    r"when\s+i\s+(?:get\s+sick|had|was\s+sick|smell|walked\s+into|worked\s+at)|"
    r"before\s+(?:my|his|her|their)\s+diagnosis|years\s+before\s+(?:he|she|they)\s+(?:was|were)\s+diagnosed|"
    r"i'?ve\s+(?:smelled|noticed|had|been\s+able\s+to\s+smell))\b",
    re.IGNORECASE,
)

HCW_SUBREDDITS = {"r/nursing", "r/medicine", "r/AskDocs"}


def classify_stance(row: pd.Series) -> str:
    lang = row["language"]
    c = str(row["clean_text"])
    sub = str(row["subreddit_or_source"])
    pid = str(row["post_id"])

    if lang == "Arabic":
        if AR_HCW_RE.search(c):
            return "Healthcare Worker Observation"
        # Check Null/Negative report (caregiver/patient explicitly reporting no odor)
        if AR_NULL_RE.search(c) and not re.search(r"(كنت\s*نشم.*مسك|ريحتها\s*مسك|رايحه\s*دهنيه|رايحه\s*عرق\s*مجهده|شميت.*رايحه\s*غريبه)", c):
            # If also strongly attacking/mocking with zero personal patient context -> Skepticism
            if AR_SKEPTIC_HUMOR_RE.search(c) and not re.search(r"(زوجي|امي|ابي|والدي|والدتي|بابا|ماما|مريضه\s*باركنسون|انا\s*باركنسون|مريضي|5ans)", c):
                return "Skepticism / Humor"
            return "Negative / Null Report"
        if AR_SKEPTIC_HUMOR_RE.search(c) and not AR_PERSONAL_EXP_RE.search(c):
            return "Skepticism / Humor"
        if AR_PERSONAL_EXP_RE.search(c):
            return "Personal / Caregiver Anecdotal Experience"
        return "Agreement / Curiosity / Cultural-Historical Reference"

    # ---------------- English (Reddit) ----------------
    # 1. Healthcare Worker Observation
    if EN_HCW_RE.search(c):
        return "Healthcare Worker Observation"
    # On r/nursing and r/medicine clinical odor threads, first-person clinical descriptions are HCW observations
    if sub in ("r/nursing", "r/medicine") and re.search(
        r"\b(patient|patients|bedside|shift|floor|unit|room|code|chart|er\b|icu\b|ed\b|or\b|clinic|ward|specialty|colostomy|ostomy|foley|trach|c\.?\s*diff|melena|gi\s+bleed|necrotic|gangrene|pseudomonas|dka|fournier|wound|ulcer|abscess|hospice|palliative|chemo|oncology|triage|admit|discharge)\b",
        c,
    ) and not re.search(r"\b(not\s+a\s+(?:nurse|doctor)|layperson|my\s+(?:mom|dad|husband|wife))\b", c):
        return "Healthcare Worker Observation"

    # 2. Negative / Null Report (strictly disease-odor negation; never triggered by
    #    olfactory dysfunction/anosmia or co-occurring positive odor detection narratives)
    has_en_personal_or_anosmia = bool(EN_PERSONAL_EXP_RE.search(c) or EN_ANOSMIA_DYSFUNCTION_RE.search(c))
    if (
        EN_NULL_RE.search(c)
        and not EN_ANOSMIA_DYSFUNCTION_RE.search(c)
        and not EN_POSITIVE_ODOR_EXP_RE.search(c)
    ):
        if EN_SKEPTIC_HUMOR_RE.search(c) and not has_en_personal_or_anosmia:
            return "Skepticism / Humor"
        return "Negative / Null Report"

    # 3. Skepticism / Humor (prioritized on r/Bossfight or when no personal anecdote)
    if pid == "RD_v34ul5" and not has_en_personal_or_anosmia:
        return "Skepticism / Humor"
    if EN_SKEPTIC_HUMOR_RE.search(c) and not has_en_personal_or_anosmia:
        return "Skepticism / Humor"

    # 4. Personal / Caregiver Anecdotal Experience (includes anosmia/hyposmia/parosmia narratives)
    if has_en_personal_or_anosmia:
        return "Personal / Caregiver Anecdotal Experience"

    # 5. Agreement / Curiosity / Cultural-Historical Reference
    return "Agreement / Curiosity / Cultural-Historical Reference"


def extract_diseases(row: pd.Series) -> dict[str, int]:
    lang = row["language"]
    c = str(row["clean_text"])
    pid = str(row["post_id"])
    res: dict[str, int] = {}

    for dname, (ar_re, en_re) in DISEASE_PATTERNS.items():
        pat = ar_re if lang == "Arabic" else en_re
        res[dname] = 1 if pat.search(c) else 0

    # Separate Parkinson's (Implicit Context) when on a PD thread without explicit PD mention
    specific_non_pd = any(
        res[k] == 1
        for k in (
            "Cancer",
            "End-of-Life / Death Odor",
            "Infections / Flu / COVID-19",
            "Diabetes",
            "Kidney / Liver Disease",
            "Alzheimer's / Dementia",
            "Schizophrenia / Psychiatric",
        )
    )
    if pid in PARKINSON_THREAD_IDS and res["Parkinson's (Explicit)"] == 0 and not specific_non_pd:
        imp_re = AR_IMPLICIT_PD_RE if lang == "Arabic" else EN_IMPLICIT_PD_RE
        res["Parkinson's (Implicit Context)"] = 1 if imp_re.search(c) else 0
    else:
        res["Parkinson's (Implicit Context)"] = 0

    res["Parkinson's (Total)"] = 1 if (res["Parkinson's (Explicit)"] or res["Parkinson's (Implicit Context)"]) else 0
    return res


def two_by_two_stats(a: int, n1: int, b: int, n2: int) -> dict[str, Any]:
    """Compare proportion a/n1 (Arabic/FB) vs b/n2 (English/Reddit)."""
    table = np.array([[a, n1 - a], [b, n2 - b]], dtype=float)
    total = n1 + n2
    chi2, p_chi2, _, expected = chi2_contingency(table, correction=True)
    if (expected < 5).any():
        _, p_val = fisher_exact(table)
        test_used = "Fisher's exact"
    else:
        p_val = p_chi2
        test_used = "Chi-square (Yates)"

    # Haldane-Anscombe correction when any cell is 0 for stable Odds Ratio & 95% CI
    t_or = table + (0.5 if (table == 0).any() else 0.0)
    or_val = (t_or[0, 0] * t_or[1, 1]) / (t_or[0, 1] * t_or[1, 0])
    se_log_or = math.sqrt(1.0 / t_or[0, 0] + 1.0 / t_or[0, 1] + 1.0 / t_or[1, 0] + 1.0 / t_or[1, 1])
    ci_low = math.exp(math.log(or_val) - 1.96 * se_log_or)
    ci_high = math.exp(math.log(or_val) + 1.96 * se_log_or)

    # Effect size Phi (Cramer's V for 2x2)
    chi2_raw, _, _, _ = chi2_contingency(table, correction=False)
    phi = math.sqrt(chi2_raw / total) if total > 0 else 0.0

    return {
        "ar_count": a,
        "ar_pct": round(100.0 * a / n1, 2) if n1 else 0.0,
        "en_count": b,
        "en_pct": round(100.0 * b / n2, 2) if n2 else 0.0,
        "test": test_used,
        "statistic": round(float(chi2), 4) if test_used.startswith("Chi") else np.nan,
        "p_value": float(p_val),
        "odds_ratio_ar_vs_en": round(or_val, 3),
        "or_ci_95_low": round(ci_low, 3),
        "or_ci_95_high": round(ci_high, 3),
        "effect_size_v_or_phi": round(phi, 4),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CLEAN, encoding="utf-8-sig")
    n_total = len(df)
    n_ar = int((df["language"] == "Arabic").sum())
    n_en = int((df["language"] == "English").sum())
    print(f"Loaded cleaned corpus: N={n_total} (Facebook/AR={n_ar}, Reddit/EN={n_en})")

    # 1. Disease extraction
    disease_cols = [
        "Parkinson's (Total)",
        "Parkinson's (Explicit)",
        "Parkinson's (Implicit Context)",
        "Cancer",
        "End-of-Life / Death Odor",
        "Infections / Flu / COVID-19",
        "Diabetes",
        "Kidney / Liver Disease",
        "Alzheimer's / Dementia",
        "Schizophrenia / Psychiatric",
        "Other / General Illness",
    ]
    dis_records = [extract_diseases(row) for _, row in df.iterrows()]
    dis_df = pd.DataFrame(dis_records)
    for col in disease_cols:
        df[f"dis__{col}"] = dis_df[col].values

    # 2. Stance classification
    df["stance"] = [classify_stance(row) for _, row in df.iterrows()]

    # 3. Descriptor extraction
    for d in DESCRIPTORS:
        cat = d["category"]
        vals = []
        for _, row in df.iterrows():
            pat = d["ar_re"] if row["language"] == "Arabic" else d["en_re"]
            vals.append(1 if pat.search(str(row["clean_text"])) else 0)
        df[f"desc__{cat}"] = vals

    # Save fully annotated dataset
    df.to_csv(OUT_ANNOTATED, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Table: Disease Counts
    # ------------------------------------------------------------------
    ar_df = df[df["language"] == "Arabic"]
    en_df = df[df["language"] == "English"]

    dis_summary_rows = []
    for col in disease_cols:
        cname = f"dis__{col}"
        tot_n = int(df[cname].sum())
        ar_n = int(ar_df[cname].sum())
        en_n = int(en_df[cname].sum())
        dis_summary_rows.append(
            {
                "condition": col,
                "total_count": tot_n,
                "total_pct": round(100.0 * tot_n / n_total, 2),
                "arabic_fb_count": ar_n,
                "arabic_fb_pct": round(100.0 * ar_n / n_ar, 2),
                "english_reddit_count": en_n,
                "english_reddit_pct": round(100.0 * en_n / n_en, 2),
            }
        )
    dis_summary = pd.DataFrame(dis_summary_rows)
    dis_summary.to_csv(OUT_DISEASE, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Table: Stance Distribution
    # ------------------------------------------------------------------
    stance_order = [
        "Personal / Caregiver Anecdotal Experience",
        "Healthcare Worker Observation",
        "Agreement / Curiosity / Cultural-Historical Reference",
        "Negative / Null Report",
        "Skepticism / Humor",
    ]
    stance_rows = []
    for st in stance_order:
        tot_n = int((df["stance"] == st).sum())
        ar_n = int((ar_df["stance"] == st).sum())
        en_n = int((en_df["stance"] == st).sum())
        stance_rows.append(
            {
                "stance": st,
                "total_count": tot_n,
                "total_pct": round(100.0 * tot_n / n_total, 2),
                "arabic_fb_count": ar_n,
                "arabic_fb_pct": round(100.0 * ar_n / n_ar, 2),
                "english_reddit_count": en_n,
                "english_reddit_pct": round(100.0 * en_n / n_en, 2),
            }
        )
    stance_summary = pd.DataFrame(stance_rows)
    stance_summary.to_csv(OUT_STANCE, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Table: Bilingual Olfactory Descriptor Lexicon
    # ------------------------------------------------------------------
    heatmap_diseases = [
        "Parkinson's (Total)",
        "Cancer",
        "End-of-Life / Death Odor",
        "Infections / Flu / COVID-19",
        "Diabetes",
        "Kidney / Liver Disease",
        "Alzheimer's / Dementia",
        "Schizophrenia / Psychiatric",
    ]
    lex_rows = []
    cooc_matrix = pd.DataFrame(0, index=[d["category"] for d in DESCRIPTORS], columns=heatmap_diseases)

    for d in DESCRIPTORS:
        cat = d["category"]
        col = f"desc__{cat}"
        sub = df[df[col] == 1]
        ar_c = int(ar_df[col].sum())
        en_c = int(en_df[col].sum())
        tot_c = len(sub)

        linked = Counter()
        for hd in heatmap_diseases:
            cnt = int(sub[f"dis__{hd}"].sum())
            cooc_matrix.loc[cat, hd] = cnt
            if cnt > 0:
                linked[hd] = cnt

        top_linked = "; ".join(f"{k} (n={v})" for k, v in linked.most_common(4))
        lex_rows.append(
            {
                "descriptor_category": cat,
                "arabic_terms": d["ar_terms"],
                "arabic_transliteration": d["ar_translit"],
                "english_terms": d["en_terms"],
                "arabic_fb_freq": ar_c,
                "english_reddit_freq": en_c,
                "total_freq": tot_c,
                "linked_diseases": top_linked if top_linked else "Other / General Illness",
            }
        )

    lex_df = pd.DataFrame(lex_rows).sort_values("total_freq", ascending=False).reset_index(drop=True)
    lex_df.to_csv(OUT_LEXICON, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Table: Cross-Linguistic Statistical Comparison (Q1 Rigor)
    # ------------------------------------------------------------------
    stats_rows: list[dict[str, Any]] = []

    # Overall 2x5 Chi-square test on Stance distribution
    ct_stance = np.array(
        [
            [int((ar_df["stance"] == st).sum()) for st in stance_order],
            [int((en_df["stance"] == st).sum()) for st in stance_order],
        ],
        dtype=float,
    )
    chi2_st, p_st, dof_st, _ = chi2_contingency(ct_stance)
    cramers_v_st = math.sqrt(chi2_st / (n_total * (min(ct_stance.shape) - 1)))
    stats_rows.append(
        {
            "domain": "Stance (Omnibus 2x5)",
            "feature": "Overall Stance Distribution",
            "ar_count": n_ar,
            "ar_pct": 100.0,
            "en_count": n_en,
            "en_pct": 100.0,
            "test": f"Chi-square (df={dof_st})",
            "statistic": round(float(chi2_st), 4),
            "p_value": float(p_st),
            "p_adj_holm": float(p_st),
            "significance": sig_stars(float(p_st)),
            "odds_ratio_ar_vs_en": np.nan,
            "or_ci_95_low": np.nan,
            "or_ci_95_high": np.nan,
            "effect_size_v_or_phi": round(cramers_v_st, 4),
        }
    )

    # Per-stance 2x2 comparisons with Holm-Bonferroni correction
    st_2x2 = []
    for st in stance_order:
        a = int((ar_df["stance"] == st).sum())
        b = int((en_df["stance"] == st).sum())
        r = two_by_two_stats(a, n_ar, b, n_en)
        r["domain"] = "Stance (2x2)"
        r["feature"] = st
        st_2x2.append(r)
    adj_st = holm_bonferroni([r["p_value"] for r in st_2x2])
    for r, pa in zip(st_2x2, adj_st):
        r["p_adj_holm"] = pa
        r["significance"] = sig_stars(pa)
        stats_rows.append(r)

    # Per-disease 2x2 comparisons with Holm-Bonferroni correction
    dis_2x2 = []
    for col in disease_cols:
        cname = f"dis__{col}"
        a = int(ar_df[cname].sum())
        b = int(en_df[cname].sum())
        r = two_by_two_stats(a, n_ar, b, n_en)
        r["domain"] = "Disease Mention (2x2)"
        r["feature"] = col
        dis_2x2.append(r)
    adj_dis = holm_bonferroni([r["p_value"] for r in dis_2x2])
    dis_sig_map = {}
    for r, pa in zip(dis_2x2, adj_dis):
        r["p_adj_holm"] = pa
        r["significance"] = sig_stars(pa)
        dis_sig_map[r["feature"]] = r["significance"]
        stats_rows.append(r)

    stats_df = pd.DataFrame(stats_rows)[
        [
            "domain",
            "feature",
            "ar_count",
            "ar_pct",
            "en_count",
            "en_pct",
            "test",
            "statistic",
            "p_value",
            "p_adj_holm",
            "significance",
            "odds_ratio_ar_vs_en",
            "or_ci_95_low",
            "or_ci_95_high",
            "effect_size_v_or_phi",
        ]
    ]
    stats_df.to_csv(OUT_STATS, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Table: Parkinson's-Only Topic-Matched Sensitivity Analysis
    # Compares 2 Arabic Facebook PD threads (FB_P01, FB_P02) strictly against
    # the 8 English Reddit Parkinson's / Joy Milne threads (PARKINSON_THREAD_IDS).
    # ------------------------------------------------------------------
    pd_df = df[df["post_id"].isin(PARKINSON_THREAD_IDS)].copy()
    pd_ar = pd_df[pd_df["language"] == "Arabic"]
    pd_en = pd_df[pd_df["language"] == "English"]
    n_pd_total = len(pd_df)
    n_pd_ar = len(pd_ar)
    n_pd_en = len(pd_en)
    n_pd_en_threads = int(pd_en["post_id"].nunique())

    sens_rows: list[dict[str, Any]] = []
    ct_pd_raw = np.array(
        [
            [int((pd_ar["stance"] == st).sum()) for st in stance_order],
            [int((pd_en["stance"] == st).sum()) for st in stance_order],
        ],
        dtype=float,
    )
    non_zero_cols = ct_pd_raw.sum(axis=0) > 0
    ct_pd = ct_pd_raw[:, non_zero_cols]
    chi2_pd, p_pd, dof_pd, _ = chi2_contingency(ct_pd)
    cramers_v_pd = math.sqrt(chi2_pd / (n_pd_total * (min(ct_pd.shape) - 1))) if n_pd_total > 0 else 0.0
    sens_rows.append(
        {
            "domain": f"Parkinson's-Only Omnibus (2x{ct_pd.shape[1]})",
            "feature": "Overall Stance Distribution (Topic-Matched)",
            "ar_count": n_pd_ar,
            "ar_pct": 100.0,
            "en_count": n_pd_en,
            "en_pct": 100.0,
            "test": f"Chi-square (df={dof_pd})",
            "statistic": round(float(chi2_pd), 4),
            "p_value": float(p_pd),
            "p_adj_holm": float(p_pd),
            "significance": sig_stars(float(p_pd)),
            "odds_ratio_ar_vs_en": np.nan,
            "or_ci_95_low": np.nan,
            "or_ci_95_high": np.nan,
            "effect_size_v_or_phi": round(cramers_v_pd, 4),
        }
    )

    pd_2x2 = []
    for st in stance_order:
        a = int((pd_ar["stance"] == st).sum())
        b = int((pd_en["stance"] == st).sum())
        r = two_by_two_stats(a, n_pd_ar, b, n_pd_en)
        r["domain"] = "Parkinson's-Only Stance (2x2)"
        r["feature"] = st
        pd_2x2.append(r)
    adj_pd = holm_bonferroni([r["p_value"] for r in pd_2x2])
    for r, pa in zip(pd_2x2, adj_pd):
        r["p_adj_holm"] = pa
        r["significance"] = sig_stars(pa)
        sens_rows.append(r)

    sens_df = pd.DataFrame(sens_rows)[
        [
            "domain",
            "feature",
            "ar_count",
            "ar_pct",
            "en_count",
            "en_pct",
            "test",
            "statistic",
            "p_value",
            "p_adj_holm",
            "significance",
            "odds_ratio_ar_vs_en",
            "or_ci_95_low",
            "or_ci_95_high",
            "effect_size_v_or_phi",
        ]
    ]
    sens_df.to_csv(OUT_SENSITIVITY, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # Publication-Ready Visualizations (300 DPI)
    # ------------------------------------------------------------------
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
        }
    )

    # Colorblind-safe Q1 palette
    COL_AR = "#0F766E"  # Deep Teal (Facebook / Arabic)
    COL_EN = "#D97706"  # Warm Amber (Reddit / English)

    # ----- Figure 1: Grouped Horizontal Bar Chart (Disease Comparison AR vs EN) -----
    fig1_cats = [
        "Parkinson's (Total)",
        "Parkinson's (Explicit)",
        "Parkinson's (Implicit Context)",
        "Cancer",
        "End-of-Life / Death Odor",
        "Infections / Flu / COVID-19",
        "Diabetes",
        "Kidney / Liver Disease",
        "Alzheimer's / Dementia",
        "Schizophrenia / Psychiatric",
        "Other / General Illness",
    ]
    f1_df = dis_summary[dis_summary["condition"].isin(fig1_cats)].copy()
    # Sort by combined prevalence descending, keeping Parkinson's sub-breakdown right under Total
    order_main = [
        "Parkinson's (Total)",
        "Parkinson's (Explicit)",
        "Parkinson's (Implicit Context)",
        "Cancer",
        "Infections / Flu / COVID-19",
        "End-of-Life / Death Odor",
        "Other / General Illness",
        "Diabetes",
        "Kidney / Liver Disease",
        "Alzheimer's / Dementia",
        "Schizophrenia / Psychiatric",
    ]
    f1_df["condition"] = pd.Categorical(f1_df["condition"], categories=order_main, ordered=True)
    f1_df = f1_df.sort_values("condition", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    y = np.arange(len(f1_df))
    bar_h = 0.37

    bars_ar = ax.barh(
        y + bar_h / 2,
        f1_df["arabic_fb_pct"],
        height=bar_h,
        color=COL_AR,
        edgecolor="white",
        linewidth=0.6,
        label=f"Facebook — Arabic (n = {n_ar})",
    )
    bars_en = ax.barh(
        y - bar_h / 2,
        f1_df["english_reddit_pct"],
        height=bar_h,
        color=COL_EN,
        edgecolor="white",
        linewidth=0.6,
        label=f"Reddit — English (n = {n_en})",
    )

    max_x = max(f1_df["arabic_fb_pct"].max(), f1_df["english_reddit_pct"].max())
    ax.set_xlim(0, max_x * 1.24)

    for bar, (_, row) in zip(bars_ar, f1_df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}% (n={int(row['arabic_fb_count'])})",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#0B4F4A",
            fontweight="bold",
        )
    for bar, (_, row) in zip(bars_en, f1_df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}% (n={int(row['english_reddit_count'])})",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#92400E",
        )

    ylabels = []
    for cond in f1_df["condition"]:
        st = dis_sig_map.get(cond, "")
        star_txt = f"  [{st}]" if st and st != "ns" else ""
        if cond in ("Parkinson's (Explicit)", "Parkinson's (Implicit Context)"):
            ylabels.append(f"  ↳ {cond}{star_txt}")
        else:
            ylabels.append(f"{cond}{star_txt}")

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9.5)
    ax.set_xlabel("Prevalence Within Platform Cohort (% of Valid Comments)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title(
        "Cross-Linguistic Comparison of Disease & Olfactory-Condition Mentions",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax.text(
        0,
        1.012,
        "Multi-label extraction; Holm-Bonferroni adjusted 2×2 significance: * p<0.05, ** p<0.01, *** p<0.001",
        transform=ax.transAxes,
        fontsize=8.8,
        color="#555555",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#999999")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_disease_comparison_ar_vs_en.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ----- Figure 2: Stacked Bar Chart (Stance Comparison Facebook AR vs Reddit EN) -----
    stance_colors = {
        "Personal / Caregiver Anecdotal Experience": "#0F766E",
        "Healthcare Worker Observation": "#2563EB",
        "Agreement / Curiosity / Cultural-Historical Reference": "#64748B",
        "Negative / Null Report": "#F59E0B",
        "Skepticism / Humor": "#DC2626",
    }
    short_labels = {
        "Personal / Caregiver Anecdotal Experience": "Personal / Caregiver Experience",
        "Healthcare Worker Observation": "Healthcare Worker Observation",
        "Agreement / Curiosity / Cultural-Historical Reference": "Agreement / Curiosity / Cultural Ref.",
        "Negative / Null Report": "Negative / Null Report",
        "Skepticism / Humor": "Skepticism / Humor",
    }

    fig, ax = plt.subplots(figsize=(11.2, 4.8), dpi=300)
    cohorts = [f"Facebook\n(Arabic, n={n_ar})", f"Reddit\n(English, n={n_en})"]
    ar_pcts = [float(stance_summary.loc[stance_summary["stance"] == s, "arabic_fb_pct"].iloc[0]) for s in stance_order]
    en_pcts = [float(stance_summary.loc[stance_summary["stance"] == s, "english_reddit_pct"].iloc[0]) for s in stance_order]
    ar_cnts = [int(stance_summary.loc[stance_summary["stance"] == s, "arabic_fb_count"].iloc[0]) for s in stance_order]
    en_cnts = [int(stance_summary.loc[stance_summary["stance"] == s, "english_reddit_count"].iloc[0]) for s in stance_order]

    lefts = np.zeros(2)
    y_pos = np.array([1, 0])
    for idx, st in enumerate(stance_order):
        vals = np.array([ar_pcts[idx], en_pcts[idx]])
        cnts = [ar_cnts[idx], en_cnts[idx]]
        bars = ax.barh(
            y_pos,
            vals,
            left=lefts,
            height=0.52,
            color=stance_colors[st],
            edgecolor="white",
            linewidth=1.2,
            label=short_labels[st],
        )
        for j, (bar, v, cnt) in enumerate(zip(bars, vals, cnts)):
            if v >= 6.5:
                txt_col = "white" if st != "Negative / Null Report" else "#1F2937"
                ax.text(
                    lefts[j] + v / 2,
                    y_pos[j],
                    f"{v:.1f}%\n(n={cnt})",
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color=txt_col,
                )
        lefts += vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels(cohorts, fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Valid Analytic Comments (%)", fontsize=10.5, fontweight="bold", labelpad=8)
    p_str = "p < 0.001" if p_st < 0.001 else f"p = {p_st:.4f}"
    ax.set_title(
        "Commenter Stance & Experiential Profile: Arabic Facebook vs. English Reddit",
        fontsize=12.5,
        fontweight="bold",
        pad=22,
        loc="left",
    )
    ax.text(
        0,
        1.03,
        f"Omnibus χ²({dof_st}) = {chi2_st:.2f}, {p_str}, Cramér's V = {cramers_v_st:.3f}  |  Small segments (<6.5%) detailed in Table 3",
        transform=ax.transAxes,
        fontsize=8.9,
        color="#444444",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_stance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ----- Figure 3: Bilingual Descriptor vs. Disease Co-Occurrence Heatmap -----
    top_desc_cats = lex_df.head(17)["descriptor_category"].tolist()
    hm_data = cooc_matrix.loc[top_desc_cats, heatmap_diseases].copy()

    # Create bilingual row labels (English Category + Arabic Transliteration)
    translit_map = {d["category"]: d["ar_translit"] for d in DESCRIPTORS}
    hm_data.index = [f"{cat}  [{translit_map[cat]}]" for cat in hm_data.index]
    hm_data.columns = [
        "Parkinson's\n(Total)",
        "Cancer",
        "End-of-Life /\nDeath",
        "Infections /\nFlu / COVID",
        "Diabetes",
        "Kidney /\nLiver",
        "Alzheimer's /\nDementia",
        "Schizophrenia /\nPsychiatric",
    ]

    fig, ax = plt.subplots(figsize=(12.2, 9.2), dpi=300)
    sns.heatmap(
        hm_data,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="#EAEAEA",
        cbar_kws={"label": "Co-Occurrence Count (Arabic + English Valid Comments)", "shrink": 0.85},
        annot_kws={"size": 9.2, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        "Bilingual Olfactory Descriptor × Disease Co-Occurrence Matrix (Combined AR + EN Corpus)",
        fontsize=12.4,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax.set_xlabel("Extracted Disease / Clinical Condition Category", fontsize=10.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Olfactory Descriptor Category  [Arabic Transliteration]", fontsize=10.5, fontweight="bold", labelpad=10)
    plt.xticks(rotation=20, ha="right", fontsize=9.2)
    plt.yticks(rotation=0, fontsize=9.0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_bilingual_descriptor_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Print comprehensive console audit
    print("\n=== DISEASE COUNTS ===")
    print(dis_summary.to_string(index=False))
    print("\n=== STANCE DISTRIBUTION ===")
    print(stance_summary.to_string(index=False))
    print("\n=== TOP BILINGUAL OLFACTORY DESCRIPTORS ===")
    print(lex_df[["descriptor_category", "arabic_fb_freq", "english_reddit_freq", "total_freq", "linked_diseases"]].head(12).to_string(index=False))
    print("\n=== CROSS-LINGUISTIC STATISTICAL TESTS ===")
    print(stats_df[["domain", "feature", "ar_pct", "en_pct", "p_value", "p_adj_holm", "significance", "odds_ratio_ar_vs_en", "effect_size_v_or_phi"]].to_string(index=False))
    print(f"\n=== PARKINSON'S-ONLY TOPIC-MATCHED SENSITIVITY ANALYSIS (AR n={n_pd_ar} [2 threads] vs EN n={n_pd_en} [{n_pd_en_threads} threads]) ===")
    print(sens_df[["feature", "ar_count", "ar_pct", "en_count", "en_pct", "test", "p_adj_holm", "significance", "odds_ratio_ar_vs_en", "or_ci_95_low", "or_ci_95_high", "effect_size_v_or_phi"]].to_string(index=False))
    print(f"Saved sensitivity table -> {OUT_SENSITIVITY}")
    print("\nSaved all tables and 300 DPI figures successfully.")


if __name__ == "__main__":
    main()
