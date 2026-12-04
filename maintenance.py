"""Educational fault-risk model using simulated independent sensor snapshots."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, confusion_matrix

FEATURES = ["temperature_c", "vibration_mm_s", "rpm", "tool_wear_min", "torque_nm"]

def simulate(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    temperature = rng.normal(72, 10, n)
    vibration = rng.lognormal(0.7, 0.45, n)
    rpm = rng.normal(1500, 180, n)
    wear = rng.uniform(0, 250, n)
    torque = rng.normal(45, 10, n)
    logit = -3.2 + 0.08*(temperature-72) + 0.65*(vibration-2) + 0.013*(wear-125) + 0.035*(torque-45) + 0.003*abs(rpm-1500)
    probability = 1/(1+np.exp(-logit))
    frame = pd.DataFrame(dict(zip(FEATURES, [temperature, vibration, rpm, wear, torque])))
    frame["fault"] = rng.binomial(1, probability)
    return frame

def train(seed=42):
    data = simulate(seed=seed)
    x_train,x_test,y_train,y_test = train_test_split(data[FEATURES], data["fault"], test_size=.25, random_state=seed, stratify=data["fault"])
    model = RandomForestClassifier(n_estimators=150, max_depth=7, min_samples_leaf=8, random_state=seed, n_jobs=1)
    model.fit(x_train,y_train)
    baseline = DummyClassifier(strategy="prior").fit(x_train,y_train)
    scores = model.predict_proba(x_test)[:,1]
    baseline_scores = baseline.predict_proba(x_test)[:,1]
    return model, y_test.to_numpy(), scores, baseline_scores

def evaluate(y, scores, threshold=.30):
    predicted = scores >= threshold
    return {"average_precision": average_precision_score(y,scores),
            "roc_auc": roc_auc_score(y,scores),
            "precision": precision_score(y,predicted,zero_division=0),
            "recall": recall_score(y,predicted,zero_division=0),
            "matrix": confusion_matrix(y,predicted,labels=[0,1])}

def predict(model, values):
    frame = pd.DataFrame([values],columns=FEATURES)
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Sensor readings must be finite.")
    return float(model.predict_proba(frame)[0,1])
