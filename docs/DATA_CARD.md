## Origin and population

All patient records are synthetic, from the semi-mechanistic T-DM1 simulator. Simulator seed and configuration are described in `SIMULATOR.md`. No clinical trial participant records or protected health information are included. Identifiers are synthetic. The dataset is a single simulated study with no independent external cohort.

## Representation

`data/sdtm` contains simplified clinical domains inspired by CDISC SDTM (DM, LB, EX, AE, DS, EG, RS, MH, VS). Event domains such as AE, EX and DS contain applicable events rather than rows for every visit. `data/adam` contains simplified analysis domains. These are educational representations without formal CDISC compliance or regulatory submission validation. The longitudinal ML backbone uses visit-level laboratory records, retaining delayed visits. Medical-history absence is encoded during derivation. Clinical context for confirmed DILI/NRH/CHF is not represented in the training data.

## Prediction targets and partitions

Labels are derived from the immediately following consecutive observed visit, excluding ineligible/terminal transitions. Delays count as visits; consequently next-visit risk differs from next administered infusion risk. Input predictors use only information through the index visit. Four endpoints capture any grade ≥3 AE, neutropenia, thrombocytopenia and AST/ALT-related liver toxicity. Cardiac toxicity is not a separate trained endpoint.

| Partition | Patients | Rows | ANY G3 positives |
|---|---:|---:|---:|
| TRAIN | 700 | 10824 | 398 |
| CAL | 150 | 2284 | 71 |
| TEST | 150 | 2308 | 85 |

The participant split is stored in `data/ml/split_manifest.csv`. The observed, imputed, engineered and final partitions are preserved for lineage. Training-only fallback parameters are fitted within development folds and on full TRAIN for frozen inference. Within-patient forward filling uses past observations only. Initial missing lag features and fallback imputation are simplified, and systematic missingness performance stress testing is absent.

## Limitations and use

Synthetic event definitions, physiology, timing, prior therapies, laboratory reference limits and exposure decisions are simplified. Missingness and missing assessments do not represent every real clinical workflow. Patient-level split protects against overlap in this simulated cohort, but does not establish site, calendar-time or real-population generalizability. This dataset is for educational analysis, software tests and reproducibility exercises.


