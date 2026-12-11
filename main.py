# Put the code for your API here.
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import CAT_FEATURES, process_data
from starter.ml.model import inference, load_artifact

# Resolve artifact paths relative to this file so the app works regardless of
# the working directory used locally or on the hosting platform.
MODEL_DIR = Path(__file__).resolve().parent / "model"
model = load_artifact(MODEL_DIR / "model.pkl")
encoder = load_artifact(MODEL_DIR / "encoder.pkl")
lb = load_artifact(MODEL_DIR / "lb.pkl")


class CensusData(BaseModel):
    """Request body for one census record. Hyphenated column names are
    mapped to Python attribute names through field aliases."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "age": 37,
                    "workclass": "Private",
                    "fnlgt": 178356,
                    "education": "HS-grad",
                    "education-num": 10,
                    "marital-status": "Married-civ-spouse",
                    "occupation": "Prof-specialty",
                    "relationship": "Husband",
                    "race": "White",
                    "sex": "Male",
                    "capital-gain": 0,
                    "capital-loss": 0,
                    "hours-per-week": 40,
                    "native-country": "United-States",
                }
            ]
        },
    )

    age: int = Field(..., examples=[37])
    workclass: str = Field(..., examples=["Private"])
    fnlgt: int = Field(..., examples=[178356])
    education: str = Field(..., examples=["HS-grad"])
    education_num: int = Field(..., alias="education-num", examples=[10])
    marital_status: str = Field(
        ..., alias="marital-status", examples=["Married-civ-spouse"]
    )
    occupation: str = Field(..., examples=["Prof-specialty"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(..., alias="capital-gain", examples=[0])
    capital_loss: int = Field(..., alias="capital-loss", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", examples=[40])
    native_country: str = Field(
        ..., alias="native-country", examples=["United-States"]
    )


class Prediction(BaseModel):
    """Response body containing the predicted salary class."""

    result: str = Field(..., examples=["<=50K"])


app = FastAPI(
    title="Census Income Prediction API",
    description="Predicts whether income exceeds $50K/yr from census data.",
    version="1.0.0",
)


@app.get("/")
async def get_root() -> dict[str, str]:
    """Return a welcome message."""
    return {"message": "Welcome to the Census Income Prediction API!"}


@app.post("/data/")
async def post_inference(data: CensusData) -> Prediction:
    """Run model inference on one census record."""
    # Rebuild a dataframe with the original (hyphenated) column names.
    df = pd.DataFrame([data.model_dump(by_alias=True)])
    X, _, _, _ = process_data(
        df,
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    pred = inference(model, X)
    return Prediction(result=lb.inverse_transform(pred)[0])
