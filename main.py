from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trained_model.pkl"
DATA_PATH = BASE_DIR / "loan_prediction_SMOTENC_1000_unique.csv"


class LoanApplication(BaseModel):
    Gender: Literal["Male", "Female"]
    Married: Literal["Yes", "No"]
    Dependents: Literal["0", "1", "2", "3+"]
    Education: Literal["Graduate", "Not Graduate"]
    Self_Employed: Literal["Yes", "No"]
    ApplicantIncome: float = Field(gt=0)
    CoapplicantIncome: float = Field(ge=0)
    LoanAmount: float = Field(gt=0)
    Loan_Amount_Term: float = Field(gt=0)
    Credit_History: Literal[0.0, 1.0]
    Property_Area: Literal["Urban", "Semiurban", "Rural"]


def load_model_artifacts():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    if not DATA_PATH.exists():
        raise RuntimeError(f"Training data file not found: {DATA_PATH}")

    model = joblib.load(MODEL_PATH)

    # Recreate the preprocessing used when the bare logistic regression model was trained.
    df = pd.read_csv(DATA_PATH).drop(columns=["Loan_ID"], errors="ignore")
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    X = pd.get_dummies(
        df.drop(columns=["Loan_Status"]),
        drop_first=True,
    )
    y = df["Loan_Status"]

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    return model, scaler, X.columns.tolist()


model, scaler, feature_columns = load_model_artifacts()

app = FastAPI(
    title="Loan Approval Prediction API",
    description="Predicts loan approval using the trained logistic regression model.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(application: LoanApplication):
    try:
        input_df = pd.DataFrame([application.model_dump()])
        encoded_df = pd.get_dummies(input_df, drop_first=True)
        encoded_df = encoded_df.reindex(columns=feature_columns, fill_value=0)

        scaled_input = scaler.transform(encoded_df)
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0]

        classes = list(model.classes_)
        probability_map = {
            str(label): float(probability[index])
            for index, label in enumerate(classes)
        }

        approved = bool(prediction == "Y" or prediction == 1)
        return {
            "loan_status": "Y" if approved else "N",
            "prediction": "Approved" if approved else "Rejected",
            "probability": {
                "Rejected": probability_map.get("N", probability_map.get("0", 0.0)),
                "Approved": probability_map.get("Y", probability_map.get("1", 0.0)),
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
