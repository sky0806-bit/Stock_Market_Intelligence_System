import joblib
import pandas as pd

MODEL_PATH = "models/random_forest_model.pkl"

model = joblib.load(MODEL_PATH)


FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Daily_Return",
    "MA_7",
    "MA_20",
    "MA_50",
    "Volatility",
    "Price_Change"
]


def predict_stock(df):

    latest = df.iloc[-1]

    X = pd.DataFrame([latest[FEATURES]])

    prediction = model.predict(X)[0]

    probability = model.predict_proba(X)[0].max()

    return prediction, probability