# Feature Specification

## Project

AI Copilot for Predicting Kadcyla (T-DM1) Toxicity

---

# Purpose

This document describes every engineered feature used by the machine learning model.

For each feature we document:

- Formula
- Clinical rationale
- Timing (to avoid data leakage)
- Supporting literature when applicable

Only information available **before the current treatment decision** is used.

---

# Raw Laboratory Variables

| Feature | Description |
|----------|-------------|
| ALT | Alanine aminotransferase |
| AST | Aspartate aminotransferase |
| ALP | Alkaline phosphatase |
| ALB | Albumin |
| BILI | Total bilirubin |
| ANC | Absolute neutrophil count |
| PLAT | Platelet count |
| LVEF | Left ventricular ejection fraction |

---

# Temporal Features

| Feature | Formula | Clinical rationale |
|----------|---------|-------------------|
| ALT_PREV | Previous ALT | Captures liver injury trajectory |
| AST_PREV | Previous AST | Captures liver injury trajectory |
| ANC_PREV | Previous ANC | Prior neutropenia strongly influences future risk |
| PLAT_PREV | Previous platelet count | Reflects cumulative marrow suppression |
| ALT_CHANGE | ALT − ALT_PREV | Measures worsening or improvement |
| ANC_CHANGE | ANC − ANC_PREV | Detects declining neutrophil trend |
| ALT_PCT_CHANGE | Relative ALT change | Normalizes change across patients |
| ANC_PCT_CHANGE | Relative ANC change | Detects rapid deterioration |
| ALT_MEAN_3 | Rolling mean (3 cycles) | Smooths biological variability |
| ANC_MIN_3 | Lowest ANC in previous 3 cycles | Captures cumulative hematologic toxicity |

---

# Exposure Features

| Feature | Formula | Clinical rationale |
|----------|---------|-------------------|
| CUM_DOSE | Running cumulative dose | Toxicity often increases with cumulative exposure |
| DOSE_INTENSITY | Received dose / Standard dose | Quantifies treatment intensity |
| PREV_DOSE | Previous cycle dose | Reflects prior treatment |
| DOSE_CHANGE | Current − Previous dose | Captures recent dose modification |
| PREV_DELAY | Previous cycle delayed | Indicates recent toxicity or poor recovery |
| PREV_REDUCTION | Previous dose reduction | Indicates prior intolerance |
| N_DELAYS | Running count of delays | Reflects chronic treatment interruption |
| N_REDUCTIONS | Running count of reductions | Reflects persistent toxicity |
| FULL_DOSE | Dose equals planned dose | Binary indicator of standard treatment |

---

# Clinical Scores

## ALT_ULN

Formula

ALT / Upper Limit of Normal

Clinical rationale

Normalizes laboratory values according to CTCAE grading.

---

## AST_ULN

Formula

AST / Upper Limit of Normal

Clinical rationale

Used for hepatotoxicity assessment.

---

## ALP_ULN

Formula

ALP / Upper Limit of Normal

Clinical rationale

Reflects cholestatic liver injury.

---

## BILI_ULN

Formula

Bilirubin / Upper Limit of Normal

Clinical rationale

Important marker of hepatic function.

---

## De Ritis Ratio

Formula

AST / ALT

Clinical rationale

Characterizes patterns of liver injury.

Reference

Fernando De Ritis, 1957.

---

## Platelet/Albumin Ratio

Formula

Platelets / Albumin

Clinical rationale

Combines nutritional status with hematologic reserve.

---

## ANC/Albumin Ratio

Formula

ANC / Albumin

Clinical rationale

Integrates immune reserve with nutritional status.

---

## ALBI Score

Formula

(log10(Bilirubin × 17.1) × 0.66) − (Albumin × 0.085)

Clinical rationale

Validated measure of liver function that avoids subjective variables.

Reference

Johnson PJ et al., Journal of Clinical Oncology (2015).

---

## APRI

Formula

(AST / AST_ULN × 100) / Platelets

Clinical rationale

Validated marker of liver fibrosis and hepatic injury.

Reference

Wai CT et al., Hepatology (2003).

---

## FIB-4

Formula

(Age × AST) / (Platelets × √ALT)

Clinical rationale

Widely validated liver fibrosis index.

Reference

Sterling RK et al., Hepatology (2006).

---

# Binary Clinical Flags

| Feature | Definition | Clinical rationale |
|----------|------------|-------------------|
| LOW_ALB | Albumin < 3.5 g/dL | Low albumin is associated with frailty, inflammation, altered pharmacokinetics, and greater toxicity risk. |
| HIGH_BILI | Bilirubin > ULN | Indicates impaired hepatic function. |
| ALT_GT3ULN | ALT ≥ 3 × ULN | Clinically significant hepatotoxicity threshold used in CTCAE. |
| AST_GT3ULN | AST ≥ 3 × ULN | Clinically significant hepatotoxicity threshold used in CTCAE. |

---

# Leakage Prevention

All engineered features are calculated using information available **before predicting the next treatment cycle**.

No future laboratory values, toxicities, or treatment decisions are used.

Targets are created only after all predictor variables have been engineered.

---

# Version History

| Version | Changes |
|----------|---------|
| v1.0 | Initial feature specification |


