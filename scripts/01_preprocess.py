#!/usr/bin/env python3
"""
Step 2: Strict Topic Relevance Cleaning, PII Scrubbing & JSON Author Deduplication.

Loads ./data/processed/merged_raw_corpus.csv and executes an auditable pipeline:
  1. PII scrubbing (embedded mentions/names -> [USER], URLs stripped) & text normalization
  2. Exact, truncated-stub ("See more"/"عرض المزيد"), and near-duplicate text removal
  3. Strict domain relevance filtering (keeping only olfactory disease detection,
     disease-specific odors, prodromal anosmia/parosmia, end-of-life odor, or direct
     stances on those claims)
  4. Same-author deduplication for Reddit JSON files ONLY: group valid Reddit comments
     by (post_id, author_hash), retain the single longest valid comment, and exclude
     redundant ones with exclusion_reason="redundant_same_author_json"

Outputs:
  - ./data/processed/cleaned_comments.csv
  - ./data/processed/excluded_noise.csv
  - ./tables/preprocessing_summary.csv
"""

from __future__ import annotations

import csv
import html
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
IN_CORPUS = ROOT / "data" / "processed" / "merged_raw_corpus.csv"
OUT_CLEAN = ROOT / "data" / "processed" / "cleaned_comments.csv"
OUT_NOISE = ROOT / "data" / "processed" / "excluded_noise.csv"
OUT_SUMMARY = ROOT / "tables" / "preprocessing_summary.csv"

# ---------------------------------------------------------------------------
# Thread categorization (derived strictly from thread topic inspection)
# ---------------------------------------------------------------------------
OFF_TOPIC_ENV_POSTS = {"RD_18ixdnw"}  # r/Columbus: asphalt plant chemical smell

MIXED_ADJACENT_POSTS = {
    "RD_1g0fn97",  # r/nursing: "smell/sight" (keep smell+disease only)
    "RD_1msd8hv",  # r/medicine: young-onset colon cancer (keep odor mentions only)
    "RD_1p0kyrm",  # r/IAmA: ENT smell loss/parosmia AMA (keep disease/post-viral smell loss)
    "RD_aj720",    # r/IAmA: congenital anosmia (keep medical/disease anosmia only)
    "RD_pscs8",    # r/IAmA: congenital anosmia (keep medical/disease anosmia only)
    "RD_v34ul5",   # r/Bossfight: Joy Milne meme thread (keep Joy Milne/smell/Parkinson's humor only)
}

# Known non-thread scraped feed items in raw_comments_anonymized.csv (FB_P01)
FB_SCRAPED_FEED_CIDS = {
    "raw_comments_anonymized__C_0002",
    "raw_comments_anonymized__C_0003",
    "raw_comments_anonymized__C_0004",
    "raw_comments_anonymized__C_0005",
    "raw_comments_anonymized__C_0006",
    "raw_comments_anonymized__C_0007",
    "raw_comments_anonymized__C_0008",
    "raw_comments_anonymized__C_0009",
    "raw_comments_anonymized__C_0010",
    "raw_comments_anonymized__C_0011",
    "raw_comments_anonymized__C_0018",
}

# Generic structural PII patterns redacted to [USER]
# Optional study-specific personal-name redaction patterns may be placed in a local,
# gitignored file at ./data/raw/local_pii_patterns.txt (one regex per line).
GENERIC_PII_PATTERNS = [
    r"\b/?u/[A-Za-z0-9_-]{2,30}\b",
    r"(?<!\w)@[A-Za-z0-9_.-]{2,30}\b",
    r"\b07\d{8}\b",  # phone numbers in ads
    r"\b01\d{9}\b",
    r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
    r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
]


def _load_pii_regex() -> re.Pattern:
    patterns = list(GENERIC_PII_PATTERNS)
    local_file = ROOT / "data" / "raw" / "local_pii_patterns.txt"
    if local_file.is_file():
        for line in local_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                patterns.append(s)
    return re.compile("|".join(patterns), re.IGNORECASE)


PII_RE = _load_pii_regex()

URL_MD_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
URL_RAW_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640\u200B-\u200F\u202A-\u202E\u2066-\u2069]")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
SEE_MORE_RE = re.compile(r"(?:\.\.\.|…)?\s*(?:See\s+more|عرض\s+المزيد)\s*$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Relevance & Exclusion Patterns
# ---------------------------------------------------------------------------
SPAM_AD_RE = re.compile(
    r"(خصم\s*\d+%|شحن\s*مجاني|توصيل\s*مجاني|اطلب\s*الان|اطلب\s*الآن|تيسترات|تسترات|"
    r"الملكيه\s*للعطور|davidoff|le\s*ci[eè]l\s*fragrance|منحه\s*حكومه\s*بروناي|"
    r"تواصل\s*معنا\s*نبعتلك|العروض\s*والهدايا|لفتره\s*محدوده|بـ\s*\d+\s*دينار|"
    r"كود\s*موقع\s*noon|spinneys|تعلن\s*عن\s*منتج|عالواتس)",
    re.IGNORECASE,
)

SCRAPER_ARTIFACT_RE = re.compile(
    r"(message\s*not\s*restored|مرحبا\s*\[user\]|كيف\s*بنقدر\s*نساعدك|"
    r"نريد\s*المتابعه\.\s*هل\s*لديك|بحسبه\s*وبرجعلك|^اوك$|^تم$|^@?followers$|"
    r"تقرير\s*طويل\s*عريض\s*وانت\s*نسيت)",
    re.IGNORECASE,
)

# Arabic relevance signals (applied to normalized Arabic clean_text)
AR_OLFACTORY_RE = re.compile(
    r"(رايح|ريح|رحته|شم|تشم|نشم|بشم|اشم|يشتم|اشتم|شامم|شممت|شميت|سميت|تشمشم|"
    r"مسك|عنبر|عرق|نفس|فم|بول|عفن|نتن|خايب|كريه|صنان|نشادر|امونيا|"
    r"دهني|زيتي|تفاح|فواكه|فاكهه|كحول|خل|استيك|اسيتون|قطران|شويط|قيح|حرق|"
    r"قش\s*مبلول|perillaldehyde|بنزين|سمك|زكيه|طيبه|حاسه\s*الشم|حاثه\s*الشم|"
    r"فاقد\w*\s*حاسه|فقدان\s*حاسه|مابشم|ماعندي\s*شم|odeur|smell|odor|scent)",
    re.IGNORECASE,
)

AR_DISEASE_RE = re.compile(
    r"(باركنسون|باركينسون|بركنسون|بانكينسون|باركيسون|باركسون|باركيلسون|بارنكسون|بركينسون|رعاش|الشلل\s*الرعاش|"
    r"سرطان|كانسر|كنسور|كنسار|لوكيميا|ورم|اورام|خبيث|س\s*ر\s*ط\s*ا\s*ن|"
    r"زهايمر|خرف|فصام|انفصام|ذهاني|وسواس|انهيار\s*عصبي|توحد|نفسيه|صرع|"
    r"انفلونزا|التهاب|زكام|برد|نشله|كورونا|كرونا|كوفيد|كوڤيد|"
    r"موت|موتي|احتضار|وفاه|توفي|مات|يموت|فراش\s*الموت|"
    r"سكري|سكر|كلي|كلوي|كبد|صفاير|hepatite|كرون|امعاء|معده|ربو|غده|شرايين|قسطره|قلب|مناعه|"
    r"مرض|مريض|امراض|مرضي|دواء|ادويه|علاج|تشخيص|مستشفي|طبيب|دكاتره|جوي|ليس|"
    r"levomede|entacapone|dbs)",
    re.IGNORECASE,
)

AR_METAPHOR_OR_NONMED_RE = re.compile(
    r"(الغدر|الخيانه|النذاله|الكذب|الفقر|النرجسي|الناس\s*الخبيثه|الصرصور|صرصار|النمل|الفئران|فار|"
    r"الحشرات|العناكب|الزلزال|طناجر|جبن\s*عرب|باميه|اقدام\s*صديقي|ريحه\s*البنزين|"
    r"المدخن\s*لايستطيع|دخن\s*جنبي|بنتي\s*قالتلي.*ريحته|احضان\s*النساء|بمعيه\s*النساء|"
    r"المشاكل\s*التي\s*تقع\s*بين\s*الازواج|حالة\s*الخصوبه|حاله\s*الخصوبه|"
    r"ريوني\s*والنمله|شياطين\s*وراء\s*المرايا|العصير\s*ناقص\s*سكر|الاكل\s*ناقص\s*(?:او\s*زايد\s*)?(?:سكر|ملح)|"
    r"ريحه\s*المطر\s*وهو\s*لسه|ريحته\s*نفاذه\s*فعلا|شبه\s*الحديد|ريحه\s*النوم\s*اقري)",
    re.IGNORECASE,
)

AR_DIRECT_STANCE_RE = re.compile(
    r"(لا\s*خطا|غير\s*صحيح|ليس\s*صحيح|كذب|كدب|هبد|هراء|مسخره|سخافه|عبيط|هبل|تخلف|"
    r"لا\s*علاقه|مالو\s*علاقه|لا\s*صحه|ماكو\s*هيج|مو\s*صح|ابدا\s*لا\s*توجد|مافي\s*ريح|مفي\s*ريح|"
    r"لا\s*ابدا\s*مستحيل|مستشفي\s*المجانين|هيشخصوه\s*مجنون|"
    r"مش\s*دايما|ماشي\s*دايما|ممكن\s*من\s*الدواء|قالي\s*طبيب|المصدر|مصدر\s*المعلوم|"
    r"اين\s*المصدر|اتفق\s*كلامها|نعم\s*وهاذي\s*حقيقه|نعم\s*لكن\s*لا\s*استطيع|"
    r"وللموت\s*ايضا\s*رايحه|نعم\s*للموت|سوره\s*يوسف|ريح\s*يوسف|سيدنا\s*يوسف|"
    r"احمد\s*خالد\s*توفيق|هانيبال\s*ليكتر|مصحه\s*عقليه|مهبوله|شما+مين|فيلم\s*رعب|"
    r"يقرون\s*الطالع|قعدتوا\s*اتشموا|انف\s*يستحق|شو\s*هالانف|الكلاب\s*المدربه|خبره\s*الكلاب|"
    r"سيده\s*اوروبيه|جوي|مقال\s*مكذوب|قرات\s*المقال|قرات\s*نفس\s*المقال|نعم\s*انا\s*اجد|"
    r"لا\s*توجد\s*ملاحضه|لا\s*يوجد\s*اي\s*رايحه|لا\s*عادي|بتاتا|n'importe\s*quoi|makanche|"
    r"عيب\s*هذا\s*الكلام|احترموا\s*مرضاكم|حذار\s*مما\s*تكتبون|النظافه|الوضوء|الوظوء|"
    r"فوائد\s*الشم|حاسه\s*الشم|الشم\s*عند)",
    re.IGNORECASE,
)

AR_NON_OLFACTORY_HEALTH_RE = re.compile(
    r"(نقص\s*فالنظر|مشكل\s*في\s*النظر|المدخنين\s*مجالهمش|شكل\s*انفه|اصوات\s*الامعاء|"
    r"لونها\s*لاسمرار|وجهه\s*ولونه|وجهها\s*يوحي|نظره\s*واعين|غبار\s*الموت\s*علي\s*وجوه|"
    r"احلام\s*لوقايع|حزن\s*شديد\s*واكتياب|جلد\s*الجفن|السباحه\s*في\s*البحر|"
    r"مفيش\s*علاجات\s*طبيعيه|كيفيه\s*الاستعمال.*الوصفه|بصه\s*عينه|استسقاء\s*و\s*تليف\s*في\s*الكبد)",
    re.IGNORECASE,
)

# English relevance signals (applied to lowercased clean_text)
EN_OLFACTORY_RE = re.compile(
    r"\b(smell\w*|odor\w*|odour\w*|scent\w*|stink\w*|stench\w*|reek\w*|whiff\w*|aroma\w*|"
    r"fragranc\w*|sniff\w*|nose|nasal|olfact\w*|anosmi\w*|hyposmi\w*|parosmi\w*|phantosmi\w*|"
    r"hyperosmi\w*|super[- ]?smell\w*|musk\w*|musty|woody|sebum|oily|greasy|sweat\w*|breath|"
    r"halitosis|fetor|acetone|fruity|syrupy|sickly\s+sweet|metallic|ammonia|putrid|rotting|"
    r"rotten|decay\w*|necrotic|rancid|yeasty|sour|pungent|acrid|burnt|chemical\s+smell|"
    r"metallic\s+taste|taste\s+and\s+smell|loss\s+of\s+smell|lost\s+(?:my|his|her|their)\s+smell|"
    r"can'?t\s+smell|couldn'?t\s+smell|no\s+sense\s+of\s+smell|sense\s+of\s+smell)\b",
    re.IGNORECASE,
)

EN_DISEASE_CLINICAL_RE = re.compile(
    r"\b(parkinson\w*|cancer\w*|tumou?r\w*|leukemia|lymphoma|melanoma|carcinoma|sarcoma|"
    r"chemo\w*|oncolog\w*|hospice|palliative|dying|death|die|died|passed\s+away|end[- ]of[- ]life|"
    r"alzheimer\w*|dementia|schizophreni\w*|psychos\w*|psychiatr\w*|bipolar|autis\w*|"
    r"diabet\w*|dka|ketoacidosis|ketone\w*|blood\s+sugar|insulin|"
    r"kidney\w*|renal|uremi\w*|dialysis|liver|hepatic|cirrhosis|hepatitis|jaundice|"
    r"infect\w*|flu|influenza|cold|strep|throat|tonsil\w*|sinus\w*|pneumonia|covid|coronavirus|"
    r"post[- ]viral|uti|urinary|sepsis|septic|gangrene|necrosis|necrotizing|fournier|"
    r"c\.?\s*diff|clostridium|pseudomonas|mrsa|bv|bacterial\s+vaginosis|yeast\s+infection|"
    r"gi\s+bleed|melena|bowel|colon|colorectal|lung|breast|prostate|pancreatic|brain|"
    r"sick|illness\w*|disease\w*|diagnos\w*|patient\w*|hospital|nurse|nursing|doctor|physician|"
    r"ent\b|clinic\w*|icu|er\b|med\s+student|biomarker\w*|voc\w*|volatile|"
    r"joy\s+milne|t[- ]?shirt|dogs?\s+(?:can\s+)?smell|medical\s+alert\s+dog|"
    r"smell\s+training|olfactory\s+training|prp|corticosteroid|steroid\s+rinse)\b",
    re.IGNORECASE,
)

EN_PURE_JOKE_OFFTOPIC_RE = re.compile(
    r"^(?:lol|lmao|lmfao|haha+|wtf|same|this|agreed?|yes|no|true|nope|yep|wow|damn|oof|"
    r"rip|f|nice|cool|interesting|thanks|thank\s+you|good\s+luck|sorry\s+for\s+your\s+loss|"
    r"username\s+checks\s+out|r/\w+)\W*$",
    re.IGNORECASE,
)

EN_ANOSMIA_NONMED_JOKES_RE = re.compile(
    r"\b(fart\w*|crop\s+dust|gassing\s+a\s+car|wash\s+your\s+ass|during\s+sex|poop\s+joke|"
    r"smoke\s+weed|smell\s+the\s+weed|skunk|asparagus\s+pee|bad\s+breath\s+on\s+a\s+date)\b",
    re.IGNORECASE,
)


def scrub_pii_and_urls(text: str) -> str:
    t = html.unescape(text)
    t = URL_MD_RE.sub(r"\1", t)
    t = URL_RAW_RE.sub("", t)
    t = PII_RE.sub("[USER]", t)
    # Collapse repeated [USER]
    t = re.sub(r"(\[USER\]\s*){2,}", "[USER] ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_arabic(text: str) -> str:
    t = AR_DIACRITICS_RE.sub("", text)
    t = EMOJI_RE.sub(" ", t)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    # Unwrap obfuscated spaced Arabic letters like "س..ر..ط..ا..ن"
    t = re.sub(r"(?<=[\u0621-\u064A])[\.\s]{1,3}(?=[\u0621-\u064A](?:[\.\s]{1,3}[\u0621-\u064A]){2,})", "", t)
    t = re.sub(r"[^\w\s\u0621-\u064A']", " ", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def normalize_english(text: str) -> str:
    t = EMOJI_RE.sub(" ", text)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[>*_`~#]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def is_pure_name_tag(raw_text: str, scrubbed_text: str) -> bool:
    s = scrubbed_text.strip()
    if s in ("[USER]", "[USER] .", ""):
        return True
    # Short text where after removing [USER] almost nothing remains
    rem = re.sub(r"\[USER\]", "", s).strip(" .,:;!؟?،-")
    if "[USER]" in s and len(rem) <= 12 and not AR_OLFACTORY_RE.search(normalize_arabic(rem)):
        return True
    return False


def classify_relevance(row: dict[str, Any]) -> tuple[bool, str]:
    """Return (is_relevant, exclusion_reason)."""
    cid = row["comment_id"]
    pid = row["post_id"]
    lang = row["language"]
    orig = row["original_text"]
    clean = row["clean_text"]

    if cid in FB_SCRAPED_FEED_CIDS:
        return False, "scraper_or_feed_artifact"

    if SPAM_AD_RE.search(orig) or SPAM_AD_RE.search(clean):
        return False, "perfume_or_commercial_spam"

    if SCRAPER_ARTIFACT_RE.search(orig) or SCRAPER_ARTIFACT_RE.search(clean):
        return False, "scraper_or_bot_artifact"

    if is_pure_name_tag(row["text"], orig):
        return False, "pure_user_tag_or_name"

    if pid in OFF_TOPIC_ENV_POSTS:
        # Only keep if explicitly discussing human disease/cancer body odor
        if re.search(r"\b(smell\s+cancer|cancer\s+(?:patients?|body)\s+smell|parkinson|joy\s+milne|disease\s+odor)\b", clean):
            return True, ""
        return False, "off_topic_environmental_odor"

    if lang == "Arabic":
        if AR_NON_OLFACTORY_HEALTH_RE.search(clean) and not AR_OLFACTORY_RE.search(clean):
            return False, "non_olfactory_health_observation"

        has_olf = bool(AR_OLFACTORY_RE.search(clean))
        has_dis = bool(AR_DISEASE_RE.search(clean))
        has_stance = bool(AR_DIRECT_STANCE_RE.search(clean))

        if AR_METAPHOR_OR_NONMED_RE.search(clean) and (not has_dis or re.search(r"(العصير\s*ناقص\s*سكر|الاكل\s*ناقص|ريحه\s*المطر)", clean)):
            return False, "non_medical_metaphor_or_everyday_odor"

        if has_olf or (has_dis and has_stance) or has_stance:
            # Exclude purely generic religious prayers/praise with no smell/stance link
            if not has_olf and not has_stance and re.search(r"^(سبحان|اللهم|ربنا|الله\s+يشف|الدعاء|rabi\s+yachfi)", clean):
                return False, "generic_phatic_or_prayer"
            return True, ""

        # Parkinson's / disease mentions on FB_P01/FB_P02 discussing the post's disease directly
        if has_dis and len(clean.split()) >= 4:
            # Check if it's purely non-olfactory general disease remark vs relevant
            if re.search(r"(مرض\s+لعين|اسوء\s*مرض|ربنا\s*يشفي|الله\s*يشف|الدعاء\s*لكل|امي\s*مريضه\s*بهذا\s*المرض\s*ربي|ليس\s*للمرض\s*علاج|حتى\s*لو\s*شخصت|حتي\s*لو\s*شخصت|ولكن\s*للاسف\s*وحتي\s*اليوم|انا\s*مصاب\s*بهذا\s*المرض|اجاني\s*المرض|باركينسون\s*ليس\s*قاتل|هل\s*له\s*علاج|اعراض\s*الزهايمر|تختلف\s*اعراضه|مرافق|المسوول\s*الاول)", clean):
                if not has_olf:
                    return False, "general_disease_comment_no_odor"
            return True, ""

        return False, "generic_phatic_or_off_topic"

    # ---------------- English (Reddit) ----------------
    if EN_PURE_JOKE_OFFTOPIC_RE.match(clean):
        return False, "short_phatic_or_reaction"

    if len(clean.split()) < 4:
        # Keep only if explicit olfactory + disease signal
        if EN_OLFACTORY_RE.search(clean) and EN_DISEASE_CLINICAL_RE.search(clean):
            return True, ""
        return False, "short_phatic_or_reaction"

    has_olf = bool(EN_OLFACTORY_RE.search(clean))
    has_dis = bool(EN_DISEASE_CLINICAL_RE.search(clean))

    # Strict dual-criterion filter for mixed/adjacent threads
    if pid in MIXED_ADJACENT_POSTS:
        if pid in ("RD_aj720", "RD_pscs8") and EN_ANOSMIA_NONMED_JOKES_RE.search(clean) and not has_dis:
            return False, "non_medical_everyday_odor_or_humor"
        if pid == "RD_1g0fn97":
            # Must explicitly mention an olfactory signal (exclude visual-only "sight" answers)
            if has_olf and (has_dis or re.search(r"\b(wound|ulcer|abscess|stool|feces|fecal|vomit|emesis|urine|pus|discharge|breath|c\.?\s*diff|melena|gi\s+bleed|necrotic|gangrene|dead|death|rotting|decay|fungal|bed\s*sore|pressure\s+ulcer|colostomy|ostomy|trach|sputum|yeast|infection|cancer|tumor)\b", clean)):
                return True, ""
            return False, "non_olfactory_or_off_topic_nursing"
        if pid == "RD_1msd8hv":
            if has_olf:
                return True, ""
            return False, "general_medical_unrelated_to_smell"
        if pid == "RD_1p0kyrm":
            # ENT AMA: keep comments discussing smell loss/parosmia/hyposmia + disease/cause/symptom
            if has_olf and re.search(r"\b(covid|viral|post[- ]viral|flu|cold|sinus|alzheimer|parkinson|dementia|neurolog|cancer|tumor|head\s+injury|tbi|concussion|anosmia|parosmia|hyposmia|phantosmia|olfactory|smell\s+loss|lost\s+(?:my|their)\s+smell|distortion|phantom\s+smell|smell\s+training)\b", clean):
                return True, ""
            return False, "general_ent_logistics_or_off_topic"
        if pid in ("RD_aj720", "RD_pscs8"):
            # Congenital anosmia AMA: keep only medical/neurological/disease-linked anosmia or disease-odor mentions
            if has_olf and re.search(r"\b(alzheimer|parkinson|dementia|covid|head\s+trauma|concussion|brain\s+injury|tumor|sinus|infection|congenital\s+anosmia|kallmann|doctor|ent\b|neurologist|diagnos|disease|illness|cancer)\b", clean):
                return True, ""
            return False, "off_topic_anosmia_lifestyle_banter"
        if pid == "RD_v34ul5":
            # Bossfight meme thread: keep direct references to Joy Milne / smelling Parkinson's
            if has_olf or re.search(r"\b(joy\s+milne|parkinson|t[- ]?shirt|smell|scent|odor|diagnos|super[- ]?smeller)\b", clean):
                return True, ""
            return False, "off_topic_meme_banter"

    # Core olfactory-disease Reddit threads
    if has_olf and has_dis:
        return True, ""

    if has_olf:
        # On core olfactory-disease threads, comments discussing smells/odors are on-topic
        # unless clearly pure everyday/bathroom humor unrelated to illness
        if EN_ANOSMIA_NONMED_JOKES_RE.search(clean) and not has_dis:
            return False, "non_medical_everyday_odor_or_humor"
        return True, ""

    if has_dis:
        # Disease discussion directly responding to an olfactory-disease thread (e.g., Joy Milne,
        # asking about diagnosis, medical alert dogs, skepticism, or negative/null experience)
        if re.search(r"\b(joy\s+milne|super[- ]?smell|t[- ]?shirt|study|studies|research|diagnos|detect|dog|canine|biomarker|voc|volatile|sebum|false\s+positive|placebo|bullshit|bs\b|fake|skeptic|anecdot|source|paper|evidence|my\s+(?:mom|dad|mother|father|wife|husband|grandma|grandpa|grandmother|grandfather|sister|brother|friend|partner|patient)|worked\s+in|hospice|icu|nurse|doctor|oncology|chemo|cancer|parkinson|alzheimer|dementia|schizophrenia|diabetes|dka|kidney|liver|c\.?\s*diff|gi\s+bleed|pseudomonas|strep|flu|death|dying)\b", clean):
            return True, ""
        return False, "general_discussion_no_olfactory_link"

    # Direct stance / skepticism / meta-discussion on core olfactory threads (must be substantial)
    if re.search(r"\b(bullshit|fake|pseudoscience|confirmation\s+bias|placebo|anecdot|peer[- ]reviewed|citation|source\?|is\s+this\s+real|is\s+this\s+true|fascinating|mind\s+blown|superpower)\b", clean):
        return True, ""

    return False, "off_topic_reply_or_banter"


def main() -> None:
    with IN_CORPUS.open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    # Step 0: Scrub PII & build normalized text for every row
    enriched: list[dict[str, Any]] = []
    for r in raw_rows:
        orig_scrubbed = scrub_pii_and_urls(r["text"])
        # Remove doubled Facebook "See less" ad repetition if present
        if " See less " in orig_scrubbed:
            orig_scrubbed = orig_scrubbed.split(" See less ")[0].strip()
        clean = normalize_arabic(orig_scrubbed) if r["language"] == "Arabic" else normalize_english(orig_scrubbed)
        item = dict(r)
        item["original_text"] = orig_scrubbed
        item["clean_text"] = clean
        enriched.append(item)

    excluded: list[dict[str, Any]] = []

    def add_excluded(row: dict[str, Any], reason: str) -> None:
        rec = {
            "comment_id": row["comment_id"],
            "post_id": row["post_id"],
            "source_platform": row["source_platform"],
            "subreddit_or_source": row["subreddit_or_source"],
            "language": row["language"],
            "author_hash": row["author_hash"],
            "original_text": row["original_text"],
            "clean_text": row["clean_text"],
            "exclusion_reason": reason,
        }
        excluded.append(rec)

    # ------------------------------------------------------------------
    # Stage 1: Truncated stubs ("See more" / "عرض المزيد")
    # ------------------------------------------------------------------
    full_clean_texts = [r["clean_text"] for r in enriched if not SEE_MORE_RE.search(r["text"])]
    after_trunc: list[dict[str, Any]] = []
    for r in enriched:
        if SEE_MORE_RE.search(r["text"]):
            stub_clean = normalize_arabic(SEE_MORE_RE.sub("", r["original_text"])) if r["language"] == "Arabic" else normalize_english(SEE_MORE_RE.sub("", r["original_text"]))
            prefix = stub_clean[:40].strip()
            has_full = bool(prefix) and any(ft.startswith(prefix) and len(ft) > len(stub_clean) + 5 for ft in full_clean_texts)
            if has_full:
                add_excluded(r, "truncated_stub_duplicate")
                continue
        after_trunc.append(r)

    # ------------------------------------------------------------------
    # Stage 2: Exact duplicate text removal (across all files & platforms)
    # ------------------------------------------------------------------
    seen_exact: set[str] = set()
    after_exact: list[dict[str, Any]] = []
    for r in after_trunc:
        key = r["clean_text"]
        if not key:
            add_excluded(r, "empty_after_normalization")
            continue
        if key in seen_exact:
            add_excluded(r, "exact_duplicate_text")
            continue
        seen_exact.add(key)
        after_exact.append(r)

    # ------------------------------------------------------------------
    # Stage 3: Near-duplicate repost removal within same post_id (len >= 40)
    # ------------------------------------------------------------------
    kept_by_post: dict[str, list[str]] = defaultdict(list)
    after_neardup: list[dict[str, Any]] = []
    # Process longer texts first so shorter near-duplicates get dropped
    after_exact_sorted = sorted(after_exact, key=lambda x: len(x["clean_text"]), reverse=True)
    for r in after_exact_sorted:
        c = r["clean_text"]
        pid = r["post_id"]
        is_nd = False
        if len(c) >= 40:
            for existing in kept_by_post[pid]:
                if c in existing:
                    is_nd = True
                    break
                if abs(len(c) - len(existing)) / max(len(c), len(existing)) < 0.15:
                    if SequenceMatcher(None, c, existing).ratio() >= 0.92:
                        is_nd = True
                        break
        if is_nd:
            add_excluded(r, "near_duplicate_text")
        else:
            kept_by_post[pid].append(c)
            after_neardup.append(r)

    # Restore stable comment_id ordering
    after_neardup.sort(key=lambda x: x["comment_id"])

    # ------------------------------------------------------------------
    # Stage 4: Strict Domain Relevance Filtering
    # ------------------------------------------------------------------
    relevant_rows: list[dict[str, Any]] = []
    for r in after_neardup:
        is_rel, reason = classify_relevance(r)
        if is_rel:
            relevant_rows.append(r)
        else:
            add_excluded(r, reason)

    # ------------------------------------------------------------------
    # Stage 5: Same-Author Deduplication (Reddit JSON ONLY)
    # Group valid Reddit comments by (post_id, author_hash); retain longest valid.
    # ------------------------------------------------------------------
    final_clean: list[dict[str, Any]] = []
    reddit_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in relevant_rows:
        if r["source_platform"] == "Reddit" and r["author_hash"] != "N/A_CSV":
            reddit_groups[(r["post_id"], r["author_hash"])].append(r)
        else:
            final_clean.append(r)

    for (_pid, _ahash), grp in sorted(reddit_groups.items()):
        if len(grp) == 1:
            final_clean.append(grp[0])
        else:
            # Retain the most informative (longest valid) comment; tie-break by comment_id
            grp_sorted = sorted(grp, key=lambda x: (-len(x["clean_text"]), x["comment_id"]))
            final_clean.append(grp_sorted[0])
            for redundant in grp_sorted[1:]:
                add_excluded(redundant, "redundant_same_author_json")

    final_clean.sort(key=lambda x: (x["source_platform"], x["post_id"], x["comment_id"]))
    excluded.sort(key=lambda x: (x["source_platform"], x["exclusion_reason"], x["comment_id"]))

    # ------------------------------------------------------------------
    # Save Cleaned Comments & Excluded Noise Audit Log
    # ------------------------------------------------------------------
    clean_fields = [
        "comment_id",
        "post_id",
        "source_platform",
        "subreddit_or_source",
        "language",
        "author_hash",
        "original_text",
        "clean_text",
        "source_file",
        "post_title",
    ]
    with OUT_CLEAN.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=clean_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(final_clean)

    noise_fields = [
        "comment_id",
        "post_id",
        "source_platform",
        "subreddit_or_source",
        "language",
        "author_hash",
        "original_text",
        "clean_text",
        "exclusion_reason",
    ]
    with OUT_NOISE.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=noise_fields)
        w.writeheader()
        w.writerows(excluded)

    # ------------------------------------------------------------------
    # Build Filtering Funnel Summary Table (Overall + Platform/Language)
    # ------------------------------------------------------------------
    def summarize_cohort(label: str, raw_sub: list[dict], excl_sub: list[dict], clean_sub: list[dict]) -> list[dict]:
        total = len(raw_sub)
        rc = Counter(e["exclusion_reason"] for e in excl_sub)
        trunc_n = rc["truncated_stub_duplicate"]
        exact_n = rc["exact_duplicate_text"] + rc["empty_after_normalization"]
        neardup_n = rc["near_duplicate_text"]
        same_auth_n = rc["redundant_same_author_json"]
        noise_n = sum(v for k, v in rc.items() if k not in {
            "truncated_stub_duplicate",
            "exact_duplicate_text",
            "empty_after_normalization",
            "near_duplicate_text",
            "redundant_same_author_json",
        })
        kept_n = len(clean_sub)
        assert total == trunc_n + exact_n + neardup_n + noise_n + same_auth_n + kept_n, (
            f"Funnel mismatch for {label}: {total} != {trunc_n+exact_n+neardup_n+noise_n+same_auth_n+kept_n}"
        )

        def pct(n: int) -> str:
            return f"{(100.0 * n / total):.2f}%" if total else "0.00%"

        return [
            {"cohort": label, "stage": "1_raw_harmonized_comments", "count": total, "pct_of_raw": pct(total)},
            {"cohort": label, "stage": "2_removed_truncated_stubs", "count": trunc_n, "pct_of_raw": pct(trunc_n)},
            {"cohort": label, "stage": "3_removed_exact_duplicates", "count": exact_n, "pct_of_raw": pct(exact_n)},
            {"cohort": label, "stage": "4_removed_near_duplicates", "count": neardup_n, "pct_of_raw": pct(neardup_n)},
            {"cohort": label, "stage": "5_removed_noise_and_off_topic", "count": noise_n, "pct_of_raw": pct(noise_n)},
            {"cohort": label, "stage": "6_removed_redundant_same_author_json", "count": same_auth_n, "pct_of_raw": pct(same_auth_n)},
            {"cohort": label, "stage": "7_final_valid_analytic_sample", "count": kept_n, "pct_of_raw": pct(kept_n)},
        ]

    summary_rows: list[dict] = []
    summary_rows.extend(summarize_cohort("Overall (All Platforms)", raw_rows, excluded, final_clean))
    summary_rows.extend(
        summarize_cohort(
            "Facebook (Arabic)",
            [r for r in raw_rows if r["source_platform"] == "Facebook"],
            [e for e in excluded if e["source_platform"] == "Facebook"],
            [c for c in final_clean if c["source_platform"] == "Facebook"],
        )
    )
    summary_rows.extend(
        summarize_cohort(
            "Reddit (English)",
            [r for r in raw_rows if r["source_platform"] == "Reddit"],
            [e for e in excluded if e["source_platform"] == "Reddit"],
            [c for c in final_clean if c["source_platform"] == "Reddit"],
        )
    )

    with OUT_SUMMARY.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cohort", "stage", "count", "pct_of_raw"])
        w.writeheader()
        w.writerows(summary_rows)

    print("=== PREPROCESSING FUNNEL SUMMARY ===")
    for row in summary_rows:
        print(f"{row['cohort']:25s} | {row['stage']:38s} | {row['count']:5d} ({row['pct_of_raw']})")

    print("\n=== EXCLUSION REASON BREAKDOWN ===")
    for (plat, reason), cnt in sorted(Counter((e["source_platform"], e["exclusion_reason"]) for e in excluded).items()):
        print(f"  {plat:10s} | {reason:38s} | {cnt:5d}")


if __name__ == "__main__":
    main()
