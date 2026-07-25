import pandas as pd

def load_metrics():
    metrics = pd.read_csv("models/model_metrics.csv")
    feature_importance = pd.read_csv("models/feature_importance.csv")
    return metrics, feature_importance