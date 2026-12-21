# Model card — frozen v1.3.0

## Intended use

Educational research demonstration of next-observed-visit grade ≥3 toxicity prediction in a synthetic T-DM1 cohort. Four binary XGBoost models, frozen preprocessing, calibration, thresholds and conformal uncertainty outputs. The model output and deterministic label-rule assessment inform a research review status. No actual clinical action is taken.

## Development

Patient-grouped TRAIN cross-validation with logistic regression and XGBoost baselines/challenger; tuning and refitting on TRAIN. 76 source predictors and 87 transformed features. Clinical imputation and deterministic longitudinal features precede the fitted ColumnTransformer. Calibrators, thresholds and split conformal artifacts are learned using CAL; locked TEST is used for evaluation. The same CAL cohort serves multiple post-training procedures and row-level conformal exchangeability is approximate for repeated visits. Tuning and development estimates do not constitute independent validation. The frozen model package has nine files per endpoint, with hash and byte-size evidence.

## Evaluation

See the metrics table in README and per-endpoint `reports/final_test/` for exact numbers, threshold confusion matrices and conformal coverage. Performance is measured on 2,308 eligible rows in 150 synthetic test patients. Rare outcomes are especially uncertain; only two TEST patients have severe neutropenia. The conformal procedure is nominally 90%; empirical coverage ranges from approximately 86% to 91%. The high scores are consistent with a simplified data-generating mechanism and cannot be extrapolated to clinical populations. The same frozen TEST predictions support regression checks; replaying them is a software check, not another independently held-out evaluation.

## Model limitations

Feature selection, subgroup analysis, error analysis and explainability are simplified. SHAP describes model behavior and does not establish causation. No external clinical validation, prospective study, validated OOD mechanism, clinical workflow usability evaluation or real-world monitoring is implemented. Missingness performance stress analysis is pending. Clinical label rules are incomplete and use fixed ULNs; confirmed DILI is a separate contextual input. CHF and NRH context are accepted but dedicated rules are absent. See `API_CONTRACT.md` for scope and required inputs and `SIMULATOR.md` for upstream limitations.

## Version and provenance

The model artifact version remains v1.3.0 as recorded at training. This is the first public portfolio candidate of that frozen model, with subsequent service fixes. Historical metadata reports commit `62afdc03f6088d1a834d7d07ad926e60dbf1998a`; the existing artifact manifest says the working tree was dirty. The uploaded snapshot has no Git metadata, so the exact source tree at original training is not reconstructed. Further provenance is recorded in the release inventory.


