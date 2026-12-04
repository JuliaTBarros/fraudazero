"""Testes unitários: não precisam dos serviços nem do dataset (`make test-unit`)."""

import pytest

# O .venv de desenvolvimento só tem ruff/pytest: sem a pilha de ML, pula (use `make test-unit`, que roda no contêiner).
for _mod in ("numpy", "pandas", "sklearn", "matplotlib"):
    pytest.importorskip(_mod)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import validation  # noqa: E402
from src.common.schema import FEATURES  # noqa: E402
from src.features import hour_of_day_cyclic, preprocessor  # noqa: E402


def _fake_rows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["Time"] = np.arange(n) * 600.0
    df["Amount"] = rng.exponential(50, n)
    return df


def test_features_contract():
    assert FEATURES[0] == "Time" and FEATURES[-1] == "Amount" and len(FEATURES) == 30


def test_hour_of_day_is_cyclic():
    # 23h59 fica perto de 0h: a distância entre os dois pontos no círculo é pequena
    out = hour_of_day_cyclic(np.array([[0.0], [86399.0], [43200.0]]))
    assert out.shape == (3, 2)
    assert np.linalg.norm(out[0] - out[1]) < 0.01
    assert np.linalg.norm(out[0] - out[2]) == pytest.approx(2.0)


def test_preprocessor_output_shape():
    X = _fake_rows()
    Xt = preprocessor().fit_transform(X)
    assert Xt.shape == (len(X), 2 + 1 + 28)  # hora (sen/cos) + Amount + V1..V28
    assert np.isfinite(Xt).all()


def test_choose_threshold_maximizes_f1():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    t, p, r, f1 = validation.choose_threshold(y, scores)
    assert (
        t == pytest.approx(0.7) and p == 1.0 and r == 1.0 and f1 == pytest.approx(1.0)
    )


def test_metrics_use_pr_auc():
    y = np.array([0, 0, 1, 1])
    m = validation.metrics(y, np.array([0.1, 0.4, 0.35, 0.8]), threshold=0.5)
    assert set(m) == {"pr_auc", "roc_auc", "recall", "precision", "f1"}
    assert m["recall"] == 0.5 and m["precision"] == 1.0


def test_split_dev_holdout_is_temporal():
    X = _fake_rows(100)
    y = pd.Series([0] * 100)
    X_dev, _, X_hold, _ = validation.split_dev_holdout(X, y)
    assert len(X_dev) == 80 and len(X_hold) == 20
    assert X_dev["Time"].max() < X_hold["Time"].min()  # holdout é sempre posterior


def test_simulator_tx_id_is_unique_per_execution():
    sim = pytest.importorskip("embedded.simulator")
    row = _fake_rows(1).iloc[0].to_dict() | {"Class": 0}
    a = sim.make_payload(1000, 0, 0, row)
    b = sim.make_payload(2000, 0, 0, row)  # contêiner reiniciado: nova execução
    assert a["tx_id"] != b["tx_id"]
    assert set(a) == {"tx_id", "ts", "features", "label"}
    assert list(a["features"]) == FEATURES


class _FakeConn:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, stmt, params=None):
        self.calls.append(params)


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def begin(self):
        return _FakeConn(self.calls)


def _msg(payload):
    import types

    return types.SimpleNamespace(payload=payload)


def _payload(tx_id, label):
    """Mensagem no formato do contrato MQTT, com as 30 features."""
    import json

    features = {f: 0.0 for f in FEATURES}
    return json.dumps(
        {"tx_id": tx_id, "ts": 0, "features": features, "label": label}
    ).encode()


def test_subscriber_persists_scored_message(monkeypatch):
    sub = pytest.importorskip("subscriber.main")
    monkeypatch.setattr(sub, "score", lambda features: (0.9, True, 12.0))
    engine = _FakeEngine()
    sub.on_message(None, engine, _msg(_payload("tx-1-0-0", 1)))
    (row,) = engine.calls
    assert row["tx_id"] == "tx-1-0-0" and row["score"] == 0.9 and row["label"] == 1


def test_subscriber_drops_invalid_message_without_crashing():
    sub = pytest.importorskip("subscriber.main")
    engine = _FakeEngine()
    sub.on_message(None, engine, _msg(b"isto nao e json"))
    sub.on_message(None, engine, _msg(b'{"sem": "features"}'))
    # Sem uma das 30 features (ou com valor não numérico) a API responderia 422: descarta na entrada
    incompleta = (
        b'{"tx_id": "tx-1-0-2", "ts": 0, "features": {"Time": 0.0}, "label": 0}'
    )
    sub.on_message(None, engine, _msg(incompleta))
    assert engine.calls == []


def test_subscriber_retries_while_postgres_is_down(monkeypatch):
    sub = pytest.importorskip("subscriber.main")
    from sqlalchemy.exc import OperationalError

    monkeypatch.setattr(sub, "DB_RETRY_S", 0)
    monkeypatch.setattr(sub, "score", lambda features: (0.1, False, 5.0))

    class _Flaky(_FakeEngine):  # Postgres fora nas 2 primeiras tentativas
        failures = 2

        def begin(self):
            if self.failures:
                self.failures -= 1
                raise OperationalError("INSERT", {}, Exception("connection refused"))
            return super().begin()

    engine = _Flaky()
    sub.on_message(
        None, engine, _msg(_payload("tx-1-0-1", 0))
    )  # não lança: espera o banco voltar
    (row,) = engine.calls
    assert row["tx_id"] == "tx-1-0-1" and engine.failures == 0


def test_atomic_csv_leaves_no_temp_file(tmp_path):
    train = pytest.importorskip("src.train")
    path = tmp_path / "stream" / "stream.csv"
    train._atomic_csv(pd.DataFrame({"a": [1, 2]}), path)
    assert pd.read_csv(path)["a"].tolist() == [1, 2]
    assert not path.with_suffix(".csv.tmp").exists()


def test_api_threshold_priority(monkeypatch):
    api = pytest.importorskip("api.main")
    monkeypatch.setattr(api.config, "FRAUD_THRESHOLD", None)
    assert api.resolve_threshold("0.468518") == pytest.approx(
        0.468518
    )  # tag do campeão
    assert api.resolve_threshold(None) == 0.5  # sem tag
    monkeypatch.setattr(api.config, "FRAUD_THRESHOLD", 0.3)
    assert api.resolve_threshold("0.468518") == 0.3  # variável de ambiente sobrescreve


def test_get_champion_only_treats_not_found_as_missing(monkeypatch):
    train = pytest.importorskip("src.train")
    from mlflow.exceptions import MlflowException
    from mlflow.protos import databricks_pb2 as codes

    def client_raising(code):
        class _Client:
            def get_model_version_by_alias(self, name, alias):
                raise MlflowException("erro simulado", error_code=code)

        return _Client

    for missing in (codes.RESOURCE_DOES_NOT_EXIST, codes.INVALID_PARAMETER_VALUE):
        monkeypatch.setattr(train, "MlflowClient", client_raising(missing))
        assert train._get_champion() is None  # modelo ou alias ainda não existe
    for outage in (codes.INTERNAL_ERROR, codes.TEMPORARILY_UNAVAILABLE):
        monkeypatch.setattr(train, "MlflowClient", client_raising(outage))
        with pytest.raises(
            MlflowException
        ):  # MLflow com problema: não vira "sem champion"
            train._get_champion()
