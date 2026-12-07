"""Validação ponta a ponta da stack rodando (`make verify`). Só usa a biblioteca padrão do Python.

Confere, na ordem do fluxo da solução:
  1. API /health no ar e com o modelo carregado
  2. Predição real no /predict (uma fraude e uma legítima do stream, se o arquivo existir)
  3. Transações chegando no Postgres via MQTT -> subscriber e sendo pontuadas (linhas novas em ~15 s)
  4. MLflow com o modelo `fraudazero@champion` registrado pela tarefa `final` (tag `threshold`)
  5. Airflow no ar (scheduler saudável)
  6. Dashboard respondendo HTTP 200

Uso: python scripts/verify_e2e.py   (endereços pelas variáveis API_URL, MLFLOW_URL, AIRFLOW_URL e
DASHBOARD_URL; padrão = portas do docker-compose.yml em localhost). Sai com código 1 se algo falhar.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = os.getenv("API_URL", "http://localhost:8000")
MLFLOW = os.getenv("MLFLOW_URL", "http://localhost:5001")
# a porta do Airflow pode vir do .env (AIRFLOW_PORT), como no docker-compose.yml
_env = Path(__file__).resolve().parent.parent / ".env"
_port = os.getenv("AIRFLOW_PORT") or next(
    (
        line.split("=", 1)[1].strip()
        for line in (_env.read_text().splitlines() if _env.exists() else [])
        if line.startswith("AIRFLOW_PORT=") and line.split("=", 1)[1].strip()
    ),
    "8080",
)
AIRFLOW = os.getenv("AIRFLOW_URL", f"http://localhost:{_port}")
DASHBOARD = os.getenv("DASHBOARD_URL", "http://localhost:8501")
MODEL, ALIAS = (
    os.getenv("MODEL_NAME", "fraudazero"),
    os.getenv("MODEL_ALIAS", "champion"),
)
WAIT_S = int(os.getenv("VERIFY_WAIT_S", "15"))
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

results = []


def check(name):
    """Decorador: roda a checagem, guarda PASS/FAIL e o detalhe, e nunca interrompe as próximas."""

    def wrap(fn):
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001 - toda falha vira FAIL com a mensagem
            ok, detail = False, f"{exc.__class__.__name__}: {exc}"
        results.append((ok, name, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        return fn

    return wrap


def http(url, payload=None, timeout=10):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode()
        return resp.status, body


def psql(sql):
    if shutil.which("docker") is None:
        raise RuntimeError("comando `docker` não encontrado no PATH")
    out = subprocess.run(
        ["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "fraudazero"]
        + ["-d", "fraudazero", "-tAc", sql],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if out.returncode:
        raise RuntimeError(out.stderr.strip() or "docker compose exec falhou")
    return out.stdout.strip()


def stream_examples():
    """Primeira fraude e primeira legítima do stream.csv (as mesmas usadas na verificação da A8)."""
    path = ROOT / "data" / "stream" / "stream.csv"
    found = {}
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                label = int(float(row["Class"]))
                found.setdefault(label, {k: float(row[k]) for k in FEATURES})
                if len(found) == 2:
                    break
    return found


print(f"FraudaZero: verificação ponta a ponta ({time.strftime('%d/%m/%Y %H:%M:%S')})\n")


@check("API /health")
def _():
    status, body = http(f"{API}/health")
    h = json.loads(body)
    detail = f"HTTP {status}, model_loaded={h.get('model_loaded')}, versão={h.get('model_version')}, limiar={h.get('threshold')}"
    return status == 200 and h.get("model_loaded") is True, detail


@check("Inferência real no /predict")
def _():
    examples = stream_examples()
    if not examples:  # sem o stream local: pelo menos valida o formato da resposta
        examples = {None: {f: 0.0 for f in FEATURES}}
    parts, ok = [], True
    for label, features in sorted(examples.items(), key=lambda kv: str(kv[0])):
        status, body = http(f"{API}/predict", {"features": features})
        r = json.loads(body)
        ok &= status == 200 and 0.0 <= r["score"] <= 1.0 and "threshold" in r
        name = {1: "fraude real", 0: "legítima real", None: "features zeradas"}[label]
        parts.append(f"{name} -> score {r['score']:.4f}, is_fraud={r['is_fraud']}")
    return ok, "; ".join(parts) + f" (limiar {r['threshold']})"


@check(f"Postgres recebendo transações via MQTT (espera {WAIT_S} s)")
def _():
    # só as linhas que chegaram durante a espera: a tabela inteira esconderia um score que parou
    start = psql("SELECT extract(epoch FROM now())")
    time.sleep(WAIT_S)
    new, scored = map(
        int,
        psql(
            "SELECT count(*), count(score) FROM transactions"
            f" WHERE received_at >= to_timestamp({float(start)})"
        ).split("|"),
    )
    detail = (
        f"+{new} linhas em {WAIT_S} s, {scored} delas com score"
        f" ({scored / max(new, 1):.0%})"
    )
    return new > 0 and scored > 0, detail


@check(f"MLflow com {MODEL}@{ALIAS}")
def _():
    status, body = http(
        f"{MLFLOW}/api/2.0/mlflow/registered-models/alias?name={MODEL}&alias={ALIAS}"
    )
    mv = json.loads(body)["model_version"]
    tags = {t["key"]: t["value"] for t in mv.get("tags", [])}
    status_r, body_r = http(f"{MLFLOW}/api/2.0/mlflow/runs/get?run_id={mv['run_id']}")
    run_name = json.loads(body_r)["run"]["info"].get("run_name", "?")
    detail = f"versão {mv['version']}, run {run_name}, limiar (tag) {tags.get('threshold', 'sem tag')}"
    if (
        "threshold" not in tags
    ):  # só o `final` grava o limiar: sem ele, ainda é o baseline
        detail += "; o campeão ainda é o baseline, espere a tarefa `final` da DAG"
    return status == 200 and "threshold" in tags, detail


@check("Airflow (webserver e scheduler)")
def _():
    status, body = http(f"{AIRFLOW}/health")
    h = json.loads(body)
    sched = h.get("scheduler", {}).get("status")
    db = h.get("metadatabase", {}).get("status")
    return status == 200 and sched == "healthy", f"metadatabase={db}, scheduler={sched}"


@check("Dashboard HTTP 200")
def _():
    status, _ = http(DASHBOARD)
    h_status, h_body = http(f"{DASHBOARD}/_stcore/health")
    return (
        status == 200 and h_body.strip() == "ok",
        f"HTTP {status}, /_stcore/health={h_body.strip()}",
    )


failed = [name for ok, name, _ in results if not ok]
print("\n" + "-" * 60)
for ok, name, _ in results:
    print(f"[{'x' if ok else ' '}] {name}")
print("-" * 60)
if failed:
    print(
        f"{len(failed)} de {len(results)} checagens falharam. Veja `make logs` e docs/DEMO.md (plano B)."
    )
    sys.exit(1)
print(f"Tudo certo: {len(results)} de {len(results)} checagens passaram.")
