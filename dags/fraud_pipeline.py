"""DAGs do FraudaZero.

- `fraudazero_pipeline` (diária): ingest -> prepare -> baseline -> final -> reload_api.
  Idempotente: cada etapa pula o que já está feito (FORCE_RETRAIN=1 refaz tudo).
- `fraudazero_monitor` (de hora em hora): consome as transações novas que chegaram pelo MQTT e foram
  pontuadas pela API (tabela `transactions`) e registra as métricas ao vivo no MLflow (`monitoramento`).
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

# O treino roda no venv /opt/train-venv (dependências separadas das do Airflow).
TRAIN = (
    "cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train"
)

# @daily: roda sozinha na 1ª subida (catchup=False); retreinar de hora em hora só gasta RAM.
with DAG(
    dag_id="fraudazero_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["fraudazero"],
    doc_md=__doc__,
) as dag:
    ingest = BashOperator(task_id="ingest", bash_command=f"{TRAIN} ingest")
    prepare = BashOperator(task_id="prepare", bash_command=f"{TRAIN} prepare")
    # baseline: registra a regressão logística (experimento `baseline`); vira champion só na 1ª vez
    baseline = BashOperator(task_id="baseline", bash_command=f"{TRAIN} baseline")
    # final: retreina o campeão de src/best_params.json (Random Forest otimizada + limiar da A8) e move
    # o alias `champion`. Na 1ª execução leva ~12 min; depois só retreina se best_params.json mudar.
    final = BashOperator(
        task_id="final",
        bash_command=f"{TRAIN} final",
        execution_timeout=timedelta(hours=1),
    )
    reload_api = BashOperator(
        task_id="reload_api",
        # falha visível se a API não recarregar (antes o `|| echo` deixava a tarefa verde mesmo assim)
        bash_command="curl -sf --retry 6 --retry-delay 10 --retry-all-errors -X POST http://api:8000/reload",
    )

    ingest >> prepare >> baseline >> final >> reload_api

with DAG(
    dag_id="fraudazero_monitor",
    start_date=datetime(2026, 1, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["fraudazero"],
    doc_md="Métricas ao vivo (PR-AUC, recall, precisão, F1, falhas, latência) no experimento `monitoramento`.",
) as monitor_dag:
    BashOperator(task_id="monitor", bash_command=f"{TRAIN} monitor")
