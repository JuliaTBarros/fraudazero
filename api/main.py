"""API de inferência. Carrega o modelo `models:/<MODEL_NAME>@<MODEL_ALIAS>` do MLflow.

Limiar de decisão (score >= limiar => fraude), em ordem de prioridade:
1. variável de ambiente `FRAUD_THRESHOLD`, se definida (útil para testar outro ponto de operação);
2. tag `threshold` da versão do modelo, gravada por `python -m src.train final` (limiar escolhido na A8);
3. 0,5.
"""

from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from src.common import config
from src.common.schema import FEATURES

DEFAULT_THRESHOLD = 0.5
state = {"model": None, "version": None, "threshold": DEFAULT_THRESHOLD}


def load_model():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(
        config.MODEL_NAME, config.MODEL_ALIAS
    )
    state["model"] = mlflow.sklearn.load_model(
        f"models:/{config.MODEL_NAME}/{mv.version}"
    )
    state["version"] = int(mv.version)
    state["threshold"] = resolve_threshold(mv.tags.get("threshold"))
    print(f"modelo v{mv.version} carregado (limiar {state['threshold']})", flush=True)


def resolve_threshold(tag_value):
    if config.FRAUD_THRESHOLD is not None:
        return config.FRAUD_THRESHOLD
    if tag_value is not None:
        return float(tag_value)
    return DEFAULT_THRESHOLD


@asynccontextmanager
async def lifespan(app):
    try:  # tenta carregar já na subida; se o modelo ainda não existe, o /predict tenta de novo
        load_model()
    except Exception as exc:  # noqa: BLE001
        print(f"Modelo ainda indisponível na subida: {exc}", flush=True)
    yield


app = FastAPI(title="FraudaZero API", lifespan=lifespan)


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    # model_version e threshold são campos extras (o contrato garante status e model_loaded)
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_version": state["version"],
        "threshold": state["threshold"],
    }


@app.post("/reload")
def reload_model():
    try:
        load_model()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503, detail=f"Modelo indisponível: {exc}"
        ) from exc
    return {
        "status": "reloaded",
        "model_version": state["version"],
        "threshold": state["threshold"],
    }


@app.post("/predict")
def predict(tx: Transaction):
    if state["model"] is None:
        try:
            load_model()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503, detail=f"Modelo indisponível: {exc}"
            ) from exc

    missing = [f for f in FEATURES if f not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Features ausentes: {missing}")

    row = pd.DataFrame([[tx.features[f] for f in FEATURES]], columns=FEATURES)
    score = float(state["model"].predict_proba(row)[0, 1])
    threshold = state["threshold"]
    return {"score": score, "is_fraud": score >= threshold, "threshold": threshold}
