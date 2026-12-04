# Industrial Fault Risk Lab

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

## Verification

```bash
python -m unittest discover -s tests -v
```

## Limitations and next steps

The model learns relationships deliberately built into the simulated dataset. Random splits are appropriate only for these independent snapshots. Real deployment requires historical machine data, time/group-aware validation, calibrated risk, maintenance costs, drift monitoring and expert safety review. Do not use this prototype to operate industrial equipment.
