from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from predict import load_model


class Vehicle(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "cylinders": 4,
                    "displacement": 140.0,
                    "horsepower": 90.0,
                    "weight": 2500.0,
                    "acceleration": 75.0,
                    "model_year": 78,
                    "origin": "usa",
                }
            ]
        },
    )

    model_year: int = Field(ge=70, le=85)
    cylinders: int = Field(ge=1, le=16)
    displacement: float = Field(gt=0)
    horsepower: float | None = Field(default=None, gt=0)
    weight: float = Field(gt=0, description="Weight in pounds")
    acceleration: float = Field(ge=70, le=82)
    origin: Literal["usa", "europe", "japan"]


class Prediction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    prediction_mpg: float = Field(gt=0)
    model_run_id: str
    unit: Literal["mpg"] = "mpg"


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, selection = load_model()
    app.state.model = model
    app.state.selection = selection
    yield
    app.state.model = None
    app.state.selection = None


app = FastAPI(title="Auto MPG API", lifespan=lifespan)


@app.get("/")
def root():
    return {
        "service": "Auto MPG Prediction API",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health")
def health(request: Request):
    model = getattr(app.state, "model", None)
    selection = getattr(app.state, "selection", None)
    if model is None or selection is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_run_id": selection.get("run_id"),
    }


@app.post("/predict", response_model=Prediction)
def predict(vehicle: Vehicle, request: Request):
    df = pd.DataFrame([vehicle.model_dump()])
    for col in df.columns.difference(["origin"]):
        df[col] = df[col].astype(float)

    pred = float(app.state.model.predict(df)[0])
    return Prediction(
        prediction_mpg=pred,
        model_run_id=app.state.selection["run_id"],
    )
