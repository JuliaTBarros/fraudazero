"""Dashboard Streamlit: transações, previsões, métricas ao vivo, modelo campeão e saúde dos serviços.

Visual: o tema fica em .streamlit/config.toml e os tokens/regras globais em app/style.css.
Todo componente novo segue os dois (veja as regras no topo do style.css): nada de cor fixa aqui,
os gráficos usam o tema do Streamlit (chartCategoricalColors).
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score
from sqlalchemy import create_engine, text

from src.common import config

st.set_page_config(page_title="FraudaZero", layout="wide")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>")
st.title("FraudaZero")
st.caption("Detecção de fraude em transações de cartão em tempo real")


@st.cache_resource
def get_engine():
    # um pool de conexões por processo (sem cache, cada interação na página criava um pool novo)
    return create_engine(config.DATABASE_URL, pool_pre_ping=True)


engine = get_engine()
QUERY = text(
    "SELECT tx_id, received_at, label, score, is_fraud, latency_ms"
    " FROM transactions ORDER BY received_at DESC LIMIT :n"
)
MODEL_METRICS = {  # métricas da run do campeão no MLflow (holdout temporal, CV e teste no stream)
    "pr_auc": "PR-AUC (holdout)",
    "recall": "Recall (holdout)",
    "precision": "Precisão (holdout)",
    "f1": "F1 (holdout)",
    "cv_valid_pr_auc_mean": "PR-AUC (5-fold)",
    "stream_pr_auc": "PR-AUC (stream, teste final)",
}


def api_health():
    try:
        return requests.get(f"{config.API_URL}/health", timeout=2).json()
    except (requests.RequestException, ValueError):
        return {}


def mlflow_ok():
    try:
        return requests.get(f"{config.MLFLOW_TRACKING_URI}/health", timeout=2).ok
    except requests.RequestException:
        return False


@st.cache_data(ttl=60, show_spinner=False)
def champion_info():
    """Versão `champion` no MLflow: nome da run, limiar (tag) e métricas registradas."""
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    run = client.get_run(mv.run_id)
    return {
        "version": mv.version,
        "run_name": run.info.run_name,
        "threshold": mv.tags.get("threshold"),
        "metrics": {
            k: run.data.metrics[k] for k in MODEL_METRICS if k in run.data.metrics
        },
    }


def confusion(scored, threshold):
    pred = scored["score"] >= threshold
    fraud = scored["label"] == 1
    tp, fp = int((pred & fraud).sum()), int((pred & ~fraud).sum())
    fn, tn = int((~pred & fraud).sum()), int((~pred & ~fraud).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
    }


def cards(items, prefix):
    for i, (col, (label, value, help_)) in enumerate(
        zip(st.columns(len(items)), items)
    ):
        with col.container(border=True, key=f"card-{prefix}-{i}"):
            st.metric(label, value, help=help_)


health = api_health()
api_threshold = health.get("threshold") or 0.5

with st.sidebar:
    st.header("Controles")
    window = st.select_slider(
        "Janela (últimas transações)",
        options=[500, 1000, 5000, 20000, 50000],
        value=5000,
    )
    threshold = st.slider(
        "Limiar (simulação)",
        0.0,
        1.0,
        float(api_threshold),
        0.01,
        help="Recalcula precisão, recall e a matriz de confusão com outro limiar, sem mudar a API."
        f" A API está usando {api_threshold:.4f}.",
    )


@st.fragment(run_every=5)
def live(window, threshold):
    try:
        df = pd.read_sql(QUERY, engine, params={"n": window})
    except Exception:  # noqa: BLE001 - tabela ainda não criada pelo subscriber
        df = pd.DataFrame()
    health = api_health()

    # --- Saúde dos serviços (monitoramento em tempo de execução) ---
    st.subheader("Saúde da solução")
    age = (
        (pd.Timestamp.now(tz="UTC") - df["received_at"].max()).total_seconds()
        if not df.empty
        else None
    )
    failures = df["score"].isna().mean() if not df.empty else None
    cards(
        [
            (
                "API / modelo",
                f"ok · v{health['model_version']}"
                if health.get("model_loaded")
                else "indisponível",
                "GET /health da API de inferência e versão do modelo carregado",
            ),
            (
                "MLflow",
                "ok" if mlflow_ok() else "indisponível",
                "GET /health do servidor MLflow",
            ),
            (
                "Postgres",
                "ok" if not df.empty else "sem dados",
                "Leitura da tabela transactions",
            ),
            (
                "Última transação",
                f"há {age:.0f} s" if age is not None else "-",
                "Idade da mensagem MQTT mais recente gravada pelo subscriber",
            ),
            (
                "Falhas de pontuação",
                f"{failures:.1%}" if failures is not None else "-",
                "Transações gravadas sem score (API fora do ar ou sem modelo)",
            ),
        ],
        "health",
    )

    if df.empty:
        st.info(
            "Aguardando as primeiras transações (o simulador começa depois que a DAG roda o `prepare`)..."
        )
        return

    scored = df.dropna(subset=["score", "label"]).copy()
    scored["label"] = scored["label"].astype(int)
    live_api = confusion(scored, api_threshold)  # o que a API decidiu (limiar em uso)
    sim = confusion(scored, threshold)  # simulação com o limiar do slider
    pr_auc = (
        average_precision_score(scored["label"], scored["score"])
        if scored["label"].nunique() == 2
        else None
    )

    # --- Indicadores ---
    st.subheader("Indicadores ao vivo")
    per_s = len(df) / max(
        (df["received_at"].max() - df["received_at"].min()).total_seconds(), 1
    )
    cards(
        [
            (
                "Transações",
                f"{len(df):,}".replace(",", "."),
                f"Últimas {window} transações recebidas",
            ),
            ("Vazão", f"{per_s:.1f}/s", "Transações por segundo na janela"),
            (
                "Alertas de fraude",
                live_api["tp"] + live_api["fp"],
                "Transações com score ≥ limiar da API",
            ),
            (
                "Fraudes reais",
                int(scored["label"].sum()),
                "Rótulo do dataset, usado só para monitorar",
            ),
            (
                "Precisão (ao vivo)",
                f"{live_api['precision']:.1%}",
                "No limiar em uso pela API",
            ),
            (
                "Recall (ao vivo)",
                f"{live_api['recall']:.1%}",
                "No limiar em uso pela API",
            ),
            (
                "PR-AUC (ao vivo)",
                f"{pr_auc:.3f}" if pr_auc is not None else "-",
                "Independe do limiar",
            ),
            (
                "Latência p95",
                f"{df['latency_ms'].quantile(0.95):.0f} ms"
                if df["latency_ms"].notna().any()
                else "-",
                "Tempo da chamada subscriber → API /predict",
            ),
        ],
        "kpi",
    )

    # --- Previsões ---
    left, right = st.columns([3, 2])
    with left, st.container(border=True, key="card-scores"):
        st.markdown("**Distribuição dos scores do modelo** (escala log)")
        plot = scored.assign(classe=scored["label"].map({0: "legítima", 1: "fraude"}))
        fig = px.histogram(
            plot, x="score", color="classe", nbins=50, log_y=True, barmode="overlay"
        )
        fig.add_vline(
            x=threshold, line_dash="dash", annotation_text=f"limiar {threshold:.2f}"
        )
        fig.update_layout(height=320, margin={"t": 10, "b": 10}, legend_title_text="")
        st.plotly_chart(fig, theme="streamlit", width="stretch")
    with right, st.container(border=True, key="card-confusion"):
        st.markdown(f"**Matriz de confusão** (limiar {threshold:.2f})")
        cm = pd.DataFrame(
            [[sim["tn"], sim["fp"]], [sim["fn"], sim["tp"]]],
            index=["real: legítima", "real: fraude"],
            columns=["prev.: legítima", "prev.: fraude"],
        )
        st.dataframe(cm, width="stretch")
        st.metric(
            "Precisão (simulada)",
            f"{sim['precision']:.1%}",
            f"{sim['precision'] - live_api['precision']:+.1%}",
        )
        st.metric(
            "Recall (simulado)",
            f"{sim['recall']:.1%}",
            f"{sim['recall'] - live_api['recall']:+.1%}",
        )

    with st.container(border=True, key="card-throughput"):
        st.markdown("**Transações e alertas por minuto**")
        ts = df.set_index("received_at").sort_index()
        per_min = pd.DataFrame(
            {
                "transações": ts.resample("1min").size(),
                "alertas": ts["is_fraud"].eq(True).astype(int).resample("1min").sum(),
            }
        )
        st.line_chart(per_min, height=240)

    st.subheader("Últimos alertas")
    alerts = scored[scored["score"] >= api_threshold][
        ["tx_id", "received_at", "score", "label"]
    ]
    st.dataframe(alerts.head(20), width="stretch", hide_index=True)


live(window, threshold)

# --- Modelo campeão (MLflow) ---
st.subheader("Modelo em produção")
try:
    info = champion_info()
except Exception:  # noqa: BLE001 - MLflow fora do ar ou modelo ainda não registrado
    st.info(
        "Modelo ainda não registrado no MLflow (aguarde a DAG `fraudazero_pipeline`)."
    )
else:
    st.caption(
        f"`models:/{config.MODEL_NAME}@{config.MODEL_ALIAS}` → versão {info['version']}"
        f" · run `{info['run_name']}` · limiar {info['threshold'] or '0,5 (padrão)'}"
    )
    if info["metrics"]:
        cards(
            [
                (MODEL_METRICS[k], f"{v:.3f}", "Registrado no MLflow")
                for k, v in info["metrics"].items()
            ],
            "model",
        )
