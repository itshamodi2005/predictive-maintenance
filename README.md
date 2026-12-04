# Industrial Fault Risk Lab

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mohamad-predictive-maintenance.streamlit.app/)
[![Tests](https://github.com/itshamodi2005/predictive-maintenance/actions/workflows/tests.yml/badge.svg)](https://github.com/itshamodi2005/predictive-maintenance/actions/workflows/tests.yml)

**[Try the interactive application](https://mohamad-predictive-maintenance.streamlit.app/)**. The free host may take a moment to wake up.

An AI-assisted predictive maintenance learning prototype. Explore how simulated sensor readings relate to fault risk and how review thresholds affect precision and recall.

**Scope:** independent synthetic sensor snapshots, not real equipment histories or time-to-failure prediction. No claim of production reliability.

## Measured hydraulic test-rig benchmark

A separate experiment evaluates binary internal pump leakage classification using **measured** sensor data from the UCI Condition Monitoring of Hydraulic Systems dataset. The existing public Streamlit demo remains synthetic and is not trained on these measurements.

- 2,205 experimental 60-second cycles; seven temperature, vibration and flow sensors.
- Five summary features per sensor (35 features). Condition labels are not input features.
- A fixed group-aware holdout separates exact combinations of component conditions, reducing leakage from repeated configurations. It is not a prospective time-based validation.
- Prior baseline, balanced logistic regression and balanced random forest; average precision, ROC AUC, balanced accuracy, precision, recall and confusion matrix.
- The script records the archive SHA-256 and produces JSON metrics. The benchmark has been run successfully; see the recorded results below.

```bash
python -m pip install -r requirements.txt
python hydraulic_benchmark.py --download
```

See [benchmark workflow](https://github.com/itshamodi2005/predictive-maintenance/actions/workflows/hydraulic-benchmark.yml) for reproducible runs. The source archive is downloaded on demand rather than redistributed in this repository.

### Recorded measured-data results (2026-12-04)

[Successful GitHub Actions run and logs](https://github.com/itshamodi2005/predictive-maintenance/actions/runs/47400622701), commit `2e4b1ad`. 1,769 training cycles (122 configuration groups), 436 test cycles (22 disjoint groups), including 195 leakage-positive test cycles.

| Model | Average precision | Balanced accuracy | Recall |
| --- | ---: | ---: | ---: |
| Prior baseline | 0.4472 | 0.5000 | 0.0000 |
| Logistic regression | 0.9972 | 0.9819 | 0.9846 |
| Random forest | 1.0000 | 1.0000 | 1.0000 |

Random forest classified all 436 test cycles correctly on this specific split. Perfect results warrant further scrutiny: controlled fault settings, correlated measurements and the single fixed group holdout may make this task unusually separable. This does not establish performance on unseen equipment or future failures. Further validation should include all group folds and chronological holdouts where feasible.

Archive SHA-256: `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`.

**Data attribution:** Helwig, N., Pignanelli, E., & Schütze, A. (2015). *Condition monitoring of hydraulic systems* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CW21](https://doi.org/10.24432/C5CW21). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Feature summaries and binary target are derived from the original measurements and labels.

These data represent a controlled test rig, not a factory deployment. This is condition classification, not prediction of future failure time.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Method

- 2,500 reproducible synthetic observations with temperature, vibration, speed, wear and torque.
- Fault labels are sampled from an explicit simulated probability model.
- Stratified 75/25 training/test split; random forest compared with a constant-prior baseline.
- Average precision, ROC AUC, precision, recall and confusion matrix.
- Interactive threshold and sensor input controls.
- No real data, API keys or paid services required.

## Example evaluation

On 625 synthetic held-out observations, average precision was 0.517 versus 0.125 for the constant-prior baseline. At a 0.30 review threshold, precision was 0.530 and recall was 0.449 (35 true positives, 43 false negatives, 31 false positives, 516 true negatives). These illustrative results show why threshold selection and further validation matter; they are not evidence of real-world industrial reliability.

## Verification

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

The model learns relationships deliberately built into the simulated dataset. Random splits are appropriate only for these independent snapshots. Real deployment requires historical machine data, time/group-aware validation, calibrated risk, maintenance costs, drift monitoring and expert safety review. Do not use this prototype to operate industrial equipment.
