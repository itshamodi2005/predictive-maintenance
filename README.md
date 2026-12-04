# Industrial Fault Risk Lab

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mohamad-predictive-maintenance.streamlit.app/)
[![Tests](https://github.com/itshamodi2005/predictive-maintenance/actions/workflows/tests.yml/badge.svg)](https://github.com/itshamodi2005/predictive-maintenance/actions/workflows/tests.yml)

**[Try the interactive application](https://mohamad-predictive-maintenance.streamlit.app/)**. The free host may take a moment to wake up.

An AI-assisted predictive maintenance learning prototype. Explore how simulated sensor readings relate to fault risk and how review thresholds affect precision and recall.

**Scope:** independent synthetic sensor snapshots, not real equipment histories or time-to-failure prediction. No claim of production reliability.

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
