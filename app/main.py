import hashlib
import json
import logging
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.preprocessing import RAW

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
logger = logging.getLogger(__name__)


def load_artifacts():
    """Загружает пайплайн и метаданные, проверяя контрольную сумму."""
    try:
        meta = json.loads((ARTIFACTS / "meta.json").read_text(encoding="utf-8"))
        model_bytes = (ARTIFACTS / "pipeline.pkl").read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != meta["model_sha256"]:
            raise ValueError("Контрольная сумма модели не соответствует метаданным")
        pipeline = joblib.load(BytesIO(model_bytes))
        if list(pipeline.classes_) != [0, 1]:
            raise ValueError("Модель должна быть бинарной (классы 0 и 1)")
        if not 0 <= meta["threshold"] <= 1 or meta["input_features"] != RAW:
            raise ValueError("Некорректный порог или список признаков")
        return {"pipeline": pipeline, "meta": meta}
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        logger.exception("Не удалось загрузить модель и метаданные")
        return {"pipeline": None, "meta": None}


@asynccontextmanager
async def lifespan(app):
    app.state.artifacts = load_artifacts()
    yield


app = FastAPI(
    title="Credit Scoring API",
    version="1.0.0",
    description="Вероятность серьёзной просрочки 90+ дней за 2 года (Give Me Some Credit).",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    utilization: float = Field(
        alias="RevolvingUtilizationOfUnsecuredLines", ge=0, allow_inf_nan=False,
        description="Доля использования необеспеченных кредитных линий")
    age: int = Field(alias="age", ge=18, le=120, description="Возраст заёмщика")
    past_due_30_59: int = Field(
        alias="NumberOfTime30-59DaysPastDueNotWorse", ge=0, le=98,
        description="Число просрочек 30-59 дней")
    debt_ratio: float = Field(alias="DebtRatio", ge=0, allow_inf_nan=False,
                              description="Отношение долга к доходу")
    monthly_income: float | None = Field(
        default=None, alias="MonthlyIncome", ge=0, allow_inf_nan=False,
        description="Месячный доход; null, если неизвестен")
    open_credit_lines: int = Field(alias="NumberOfOpenCreditLinesAndLoans", ge=0)
    late_90: int = Field(alias="NumberOfTimes90DaysLate", ge=0, le=98)
    real_estate_loans: int = Field(alias="NumberRealEstateLoansOrLines", ge=0)
    past_due_60_89: int = Field(alias="NumberOfTime60-89DaysPastDueNotWorse", ge=0, le=98)
    dependents: int | None = Field(
        default=None, alias="NumberOfDependents", ge=0,
        description="Число иждивенцев; null, если неизвестно")


def _state():
    return app.state.artifacts


@app.get("/health")
def health():
    state = _state()
    loaded = state["pipeline"] is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_version": state["meta"]["model_version"] if loaded else "unknown",
    }


@app.get("/model-info")
def model_info():
    meta = _state()["meta"]
    if meta is None:
        raise HTTPException(status_code=503, detail="Метаданные модели недоступны")
    return meta


@app.post("/predict")
def predict(req: PredictRequest):
    state = _state()
    pipeline, meta = state["pipeline"], state["meta"]
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена. Выполните python train.py")

    row = req.model_dump(by_alias=True)
    frame = pd.DataFrame([row], columns=RAW).astype("float64")
    probability = float(pipeline.predict_proba(frame)[0, 1])
    threshold = meta["threshold"]
    predicted = int(probability >= threshold)
    income_missing = req.monthly_income is None

    if predicted:
        reason = "вероятность просрочки не ниже порога"
    elif income_missing:
        reason = "доход не указан"
    else:
        reason = None

    return {
        "predicted_class": predicted,
        "class_name": meta["class_names"][predicted],
        "probability": probability,
        "threshold": threshold,
        "requires_review": bool(predicted or income_missing),
        "review_reason": reason,
        "model_version": meta["model_version"],
    }