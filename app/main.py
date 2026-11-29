import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Setup JSON logging to stdout
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "message": record.getMessage(),
        }
        if hasattr(record, "props") and isinstance(record.props, dict):
            log_data.update(record.props)
        return json.dumps(log_data)

logger = logging.getLogger("mp223_prediction_service")
logger.setLevel(logging.INFO)
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(JsonFormatter())
logger.handlers = [stream_handler]
logger.propagate = False

app = FastAPI(
    title="MP223 Wheat Yield Prediction Service",
    description="FastAPI service for predicting wheat yield per acre for Guwahati Kisan Producer Company",
    version="1.0",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PARAMS_PATH = ROOT_DIR / "params.yaml"

# Load settings from params.yaml if present
MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
if PARAMS_PATH.exists():
    try:
        with open(PARAMS_PATH, "r") as f:
            params = yaml.safe_load(f)
            if params and "paths" in params and "model_path" in params["paths"]:
                MODEL_PATH = ROOT_DIR / params["paths"]["model_path"]
    except Exception as e:
        logger.warning(f"Could not load params.yaml: {e}")

_model = None


def get_model():
    """Load and cache the trained champion model from models/model.joblib."""
    global _model
    if _model is None:
        candidate_paths = [
            MODEL_PATH,
            Path("models/model.joblib"),
            Path("/app/models/model.joblib"),
        ]
        for path in candidate_paths:
            if path.exists():
                _model = joblib.load(path)
                logger.info(f"Loaded champion model from {path}")
                break
        if _model is None:
            raise RuntimeError(f"Champion model not found at {MODEL_PATH}")
    return _model


class PredictionRequest(BaseModel):
    rainfall_mm: float = Field(..., le=2000, description="Rain during season in mm (must be <= 2000)")
    fertilizer_kg: float = Field(..., description="Fertilizer used per acre in kg")
    sowing_delay_days: float = Field(..., description="Days sown after ideal date")
    irrigation_count: float = Field(..., description="Number of irrigations")
    soil_ph: float = Field(..., description="Soil pH")
    farm_acres: float = Field(..., ge=0, description="Size of farm in acres (must be >= 0)")
    seed_variety: str = Field(..., description="Seed variety")
    tehsil: str = Field(..., description="Sub-district tehsil")


class PredictionResponse(BaseModel):
    yield_qtl_per_acre: float = Field(..., description="Predicted wheat yield in quintals per acre")
    prediction: Optional[float] = Field(None, description="Yield prediction")


@app.get("/health")
def health() -> Dict[str, str]:
    """Health check endpoint required by deployment and Kubernetes probes."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict wheat yield per acre based on 8 input features."""
    model = get_model()

    input_df = pd.DataFrame([{
        "rainfall_mm": payload.rainfall_mm,
        "fertilizer_kg": payload.fertilizer_kg,
        "sowing_delay_days": payload.sowing_delay_days,
        "irrigation_count": payload.irrigation_count,
        "soil_ph": payload.soil_ph,
        "farm_acres": payload.farm_acres,
        "seed_variety": payload.seed_variety,
        "tehsil": payload.tehsil,
    }])

    pred = float(model.predict(input_df)[0])

    # Structured JSON log line to stdout (no personal identifiable details)
    logger.info(
        "Prediction made successfully",
        extra={
            "props": {
                "event": "predict",
                "seed_variety": payload.seed_variety,
                "tehsil": payload.tehsil,
                "yield_qtl_per_acre": round(pred, 4),
            }
        },
    )

    return PredictionResponse(
        yield_qtl_per_acre=round(pred, 4),
        prediction=round(pred, 4),
    )
