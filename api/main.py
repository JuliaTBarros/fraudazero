"""API de inferência. Carrega o modelo `models:/<MODEL_NAME>@<MODEL_ALIAS>` do MLflow.

Limiar de decisão (score >= limiar => fraude), em ordem de prioridade:
1. variável de ambiente `FRAUD_THRESHOLD`, se definida (útil para testar outro ponto de operação);
2. tag `threshold` da versão do modelo, gravada por `python -m src.train final` (limiar escolhido na A8);
3. 0,5.

O modelo é recarregado pelo `POST /reload` (tarefa `reload_api` da DAG) e, como rede de segurança,
sozinho: a cada MODEL_REFRESH_S segundos o /predict confere se o alias `champion` mudou de versão.
"""

import os
import threading
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from src.common import config
from src.common.schema import FEATURES

DEFAULT_THRESHOLD = 0.5
REFRESH_S = float(os.getenv("MODEL_REFRESH_S", "60"))
state = {
    "model": None,
    "version": None,
    "threshold": DEFAULT_THRESHOLD,
    "checked_at": 0.0,
}
_lock = (
    threading.Lock()
)  # os endpoints síncronos rodam em várias threads: um carregamento por vez


def _champion():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    return MlflowClient().get_model_version_by_alias(
        config.MODEL_NAME, config.MODEL_ALIAS
    )


def load_model(mv=None):
    with _lock:
        mv = mv or _champion()
        model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{mv.version}")
        _single_thread(model)
        state.update(
            model=model,
            version=int(mv.version),
            threshold=resolve_threshold(mv.tags.get("threshold")),
            checked_at=time.monotonic(),
        )
    print(f"modelo v{mv.version} carregado (limiar {state['threshold']})", flush=True)


def _single_thread(model):
    """A API pontua UMA transação por chamada: com n_jobs=-1 (como a RF foi treinada), cada predição
    dispara um pool de threads e o custo do pool domina a latência. Com n_jobs=1 o resultado é o mesmo."""
    clf = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(clf, "n_jobs"):
        clf.n_jobs = 1


def refresh_if_champion_changed():
    """Barato (uma chamada ao MLflow por minuto, no máximo); nunca derruba o /predict."""
    if time.monotonic() - state["checked_at"] < REFRESH_S:
        return
    state["checked_at"] = time.monotonic()
    try:
        mv = _champion()
        if int(mv.version) != state["version"]:
            load_model(mv)
    except Exception as exc:  # noqa: BLE001 - MLflow fora do ar: segue com o modelo atual
        print(f"Checagem do champion falhou: {exc}", flush=True)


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
        # sem modelo ainda (DAG rodando): tenta no máximo a cada 10 s, em vez de a cada transação
        if time.monotonic() - state["checked_at"] < 10:
            raise HTTPException(status_code=503, detail="Modelo ainda não registrado")
        state["checked_at"] = time.monotonic()
        try:
            load_model()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503, detail=f"Modelo indisponível: {exc}"
            ) from exc
    else:
        refresh_if_champion_changed()

    missing = [f for f in FEATURES if f not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Features ausentes: {missing}")

    row = pd.DataFrame([[tx.features[f] for f in FEATURES]], columns=FEATURES)
    score = float(state["model"].predict_proba(row)[0, 1])
    threshold = state["threshold"]
    return {"score": score, "is_fraud": score >= threshold, "threshold": threshold}
