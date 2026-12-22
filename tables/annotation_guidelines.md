# Human Validation Annotation Guidelines (Olfactory Disease Detection Study)

**Validation Sheet:** `./tables/human_validation_sample.csv` (`N = 150`: 75 Arabic Facebook + 75 English Reddit, randomly shuffled and strictly blind to automated labels)

---

## 1. Instructions for the Human Rater

1. Open `./tables/human_validation_sample.csv` in Excel, LibreOffice Calc, or a CSV editor (ensure **UTF-8** encoding so Arabic script renders cleanly).
2. Read each comment in `original_text` carefully.
3. Fill in **`manual_stance`** with **exactly one primary stance** (you may enter either the exact full category name OR its numeric shortcut `1`–`5`; `scripts/04_evaluate_kappa.py` accepts both).
4. Optionally record observed conditions or odor notes in **`manual_disease_notes`** (e.g., `Parkinson's (musk)`, `Diabetes (sweet breath)`, `End-of-life`, `Prodromal anosmia`, `None`).
5. Save the file as UTF-8 CSV (keeping the filename `./tables/human_validation_sample.csv`), then run:
   ```powershell
   .\.venv\Scripts\python.exe scripts/04_evaluate_kappa.py
   ```

---

## 2. Primary Stance Definitions & Priority Hierarchy

When a comment contains elements of multiple categories, apply the **priority order below (1 → 5)** so coding remains consistent across raters:

| Code | Exact `manual_stance` Label | Inclusion Criteria & Coding Rules | Decision Boundary / Edge Cases |
|---:|---|---|---|
| **1** | `Healthcare Worker Observation` | Commenter self-identifies as a clinician or healthcare worker (nurse, physician, ENT, resident, hospice/ICU/ER/oncology staff, former hospital employee, medical/nursing student) reporting clinical or bedside observations of disease/end-of-life odors or patient olfactory symptoms. | **Priority #1:** If a nurse or doctor describes smelling *C. diff*, DKA, necrotic tumors, or dying patients at work, code as `1` (even if they also express agreement or humor). If a clinician explicitly states they *never* smelled a disease across their patients, code as `1` if framed primarily as a clinical observation, or `4` if framed strictly as a null report. |
| **2** | `Negative / Null Report` | Commenter explicitly reports **not** detecting an unusual/distinctive odor in themselves, a relative, or a patient with a target condition (e.g., *"My mother has Parkinson's and has no smell at all"*, *"مافي أي رائحة غريبة"*), or directly contradicts the odor claim from lived patient/caregiver experience. | Distinguish from `5` (*Skepticism / Humor*): code `2` when the commenter grounds their statement in **absence of an observed odor** (lived null experience); code `5` when they dismiss the concept abstractly as fake/nonsense/satire without a null-odor report. |
| **3** | `Skepticism / Humor` | Expresses disbelief, calls the claim fake/lie/nonsense/confirmation bias/pseudoscience (e.g., *"كذب في كذب"*, *"هبد"*, *"bullshit"*), criticizes the post as stigmatizing patients, or makes jokes/satire/memes about smelling diseases or Joy Milne (e.g., *"Hannibal Lecter"*, *"giver of Parkinson's"*). | If a comment mixes a genuine first-person medical/caregiver odor experience with a brief laugh (e.g., *"haha"*), prioritize `4` (*Personal / Caregiver Anecdotal Experience*). |
| **4** | `Personal / Caregiver Anecdotal Experience` | Non-clinician first-person or family/friend caregiver account of personally smelling a disease/death/infection odor on a relative, partner, friend, or self, OR reporting personal/family prodromal or post-viral anosmia/parosmia/hyposmia linked to illness (e.g., Alzheimer's, COVID-19, Parkinson's, diabetes, cancer). | Must reflect **personal or close-circle lived experience** (not abstract agreement or second-hand media recall). |
| **5** | `Agreement / Curiosity / Cultural-Historical Reference` | General agreement/endorsement without a personal anecdote, scientific curiosity or questions (e.g., *"What does cancer smell like?"*, *"Source?"*), explanations of VOCs/medical detection dogs/sebum biology, or cultural, historical, and religious references (e.g., Surah Yusuf 12:94, classical physicians diagnosing by smell). | **Default bucket** for relevant on-topic comments that do not meet criteria `1`–`4`. |

---

## 3. Quick-Reference Code Cheatsheet

- `1` = `Healthcare Worker Observation`
- `2` = `Negative / Null Report`
- `3` = `Skepticism / Humor`
- `4` = `Personal / Caregiver Anecdotal Experience`
- `5` = `Agreement / Curiosity / Cultural-Historical Reference`
