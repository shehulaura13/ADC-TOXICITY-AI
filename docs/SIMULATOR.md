# Simulator: design, assumptions and limitations

Version 1.0.0; configured final seed 20260814 and 1,000 patients (`SIMULATED_DATASET/simulator_config.py`). A semi-mechanistic educational cohort inspired by the historical EMILIA trial in previously treated HER2-positive advanced breast cancer. It does not reproduce individual EMILIA patients, all protocol criteria, contemporary treatment sequencing, or a validated population PK/PD model.

## Population and baseline

The configured population uses truncated age 26–84 years, weight 38–130 kg, ECOG 0/1/2 probabilities 61/36/3%, and prior therapy lines 1/2/3 probabilities 65/28/7%. The source code declares literature/trial inspiration for population parameters; the exact parameter-level provenance is incomplete. These are simulation assumptions rather than verified estimates for all clinical populations. Prior anthracycline exposure is sampled at 62%; liver, lung, bone and brain metastasis probabilities are 31%, 28%, 46% and 8%. Prior therapy and metastatic disease are simplified baseline descriptors.

Baseline eligibility implemented in `constants.py`: age 18–90 years, LVEF ≥50%, ANC ≥1.5 × 10^9/L, platelets ≥100 × 10^9/L, albumin ≥2.5 g/dL, AST and ALT ≤2.5 times the fixed upper limit of normal (ULN), and bilirubin ≤1.5 times ULN. The configured distribution bounds define sampling, eligibility restricts baseline inclusion, and separate biological/numerical bounds limit simulated values or stabilize calculations. These layers serve different purposes. See `population.py` for the actual laboratory distributions and `generate_patient.py` for sampling and eligibility.

The biological-validation constants include ALT/AST ≤2000 U/L, platelets 5–1000 × 10^9/L, ANC ≥0.05 × 10^9/L, albumin 1–6 g/dL and bilirubin 0.1–20 mg/dL. Individual PD equations apply additional clipping, and these software bounds are neither universal physiological limits nor clinical decision limits.

## Exposure and visit chronology

The simulator sets the baseline visit to cycle 0, with no administered T-DM1, and initializes the starting dose level. Nominal treatment interval is 21 days and delay interval is seven days. `create_next_visit` advances the date using the previous decision, copies prior laboratory measurements and initializes a new decision. `evaluate_treatment` uses the previous visit's toxicity and other state to select the current dose/delay/discontinuation. `simulate_cycle` then generates exposure and PD changes, stores the updated visit and increments cumulative exposure. This makes the visit row a post-exposure simulated observation, rather than a precisely timestamped pre-infusion clinical assessment. The date interval is based on the preceding decision while the PD interval is based on the current decision, which can disagree at treatment/delay transitions.

The visit index counts delays as visits. The programmed cap of 18 visits/cycles leads to a terminal discontinuation record at index 19 when the cap is reached, with the reason maximum number of cycles. Two consecutive delays can cause dose reduction or discontinuation if no lower level is available. Baseline, delay and terminal records are not equivalent to administered infusions. Patient-level treatment status/history fields and some metadata are not consistently synchronized with all visit-level decisions; visit records are the basis of the downstream datasets.

## PK/PD

Illustrative dose is dose level (mg/kg) × weight (kg). Volume starts from 3.13 L at 70 kg, scaled by body weight and clipped to 2–6 L. Clearance starts at 0.68 L/day, with multiplicative heuristic adjustments for age, weight, albumin, tumor burden, frailty, chronic liver reserve and acute liver injury; clipped at 0.30–1.50 L/day. Exposure and pharmacodynamic effects are simplified. No independent verification of the equation coefficients or direct reproduction of a published model is claimed. The model approximates marrow and liver injury/recovery, tumor response/resistance and cardiac effects. It does not represent all biologic mechanisms of ADC resistance, exposure kinetics or concomitant treatment.

## Important limitations

- Artificial longitudinal correlations and simplified rules may make prediction substantially easier than in real oncology data.
- LVEF and RECIST-like evaluations are present in every visit in the current implementation. Real assessment schedules vary. LVEF is clipped at the baseline eligibility minimum of 50%, suppressing severe cardiac events (the code grades severe LVEF below 40%). This limits cardiac modeling.
- RECIST-like progression thresholds are simplified; the absolute 5 mm growth criterion and full lesion/new-lesion rules are absent.
- The liver ML endpoint is based on ALT/AST toxicity grades; bilirubin, alternative causes, DILI and NRH require separate clinical assessment. The synthetic adverse-event model is incomplete.
- Treatment status and patient history are only partially maintained across visits. Administrative study termination is simplified as discontinuation.
- Timing, missingness, lab sampling, prior therapy, acute illnesses, concomitant medicines, site effects, documentation noise and competing clinical events are simplified or absent. The current data cannot establish clinical performance or generalize to contemporary treatment practice.

## References

Verma S et al. Trastuzumab emtansine for HER2-positive advanced breast cancer. NEJM 2012;367:1783–1791. https://doi.org/10.1056/NEJMoa1209124

US FDA, KADCYLA prescribing information (2026), reference 5769956. https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/125427s125lbl.pdf

These sources contextualize the research question. The simulator is AI-assisted heuristic code with incomplete equation-level provenance.
