"""Dashboard Streamlit do FraudaZero: monitor antifraude em tempo real.

Três abas: "Operação ao vivo" (balanço financeiro, fluxo e transações suspeitas), "Modelo e limiar"
(simulador de limiar, quadro de decisões e métricas do campeão no MLflow) e "Infraestrutura"
(saúde dos serviços, latência e falhas). Tudo é lido da infraestrutura em tempo de execução:
Postgres (tabela `transactions`, gravada pelo subscriber), API (/health) e MLflow.

Visual: o tema fica em .streamlit/config.toml e os tokens/classes em app/style.css. Nenhuma cor
fixa aqui: os gráficos leem as cores do próprio config.toml (função `palette`).
"""

import html
import tomllib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError

from src.common import config

ROOT = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="FraudaZero: monitor antifraude", layout="wide")
# O CSS é reinjetado com o cabeçalho a cada execução do fragmento (st.markdown): um st.html só com
# <style> cai no "event container", que o Streamlit limpa quando o fragmento roda de novo, e um
# <style> misturado a conteúdo no st.html é removido pelo sanitizador.
CSS = (Path(__file__).parent / "style.css").read_text()

QUERY = text(
    "SELECT tx_id, received_at, label, score, is_fraud, latency_ms,"
    " (features->>'Amount')::float AS amount"
    " FROM transactions ORDER BY received_at DESC LIMIT :n"
)
WINDOWS = {"1 mil": 1000, "5 mil": 5000, "20 mil": 20000, "50 mil": 50000}
MODEL_METRICS = [  # (métrica da run do campeão no MLflow, rótulo, formato)
    ("pr_auc", "PR-AUC no holdout temporal", "{:.3f}"),
    ("cv_temporal_valid_pr_auc_mean", "PR-AUC no 5-fold temporal", "{:.3f}"),
    ("recall", "Recall no holdout", "{:.1%}"),
    ("precision", "Precisão no holdout", "{:.1%}"),
    ("stream_pr_auc", "PR-AUC no stream (teste final)", "{:.3f}"),
    ("stream_recall", "Recall no stream", "{:.1%}"),
    ("stream_precision", "Precisão no stream", "{:.1%}"),
]


# ---------- infraestrutura (conexões e leituras) ----------


@st.cache_resource
def get_engine():
    # um pool de conexões por processo (sem cache, cada interação na página criava um pool novo)
    return create_engine(config.DATABASE_URL, pool_pre_ping=True)


engine = get_engine()


def load_transactions(n):
    """Últimas `n` transações. Devolve (DataFrame, erro); o erro é None se só falta a tabela."""
    try:
        df = pd.read_sql(QUERY, engine, params={"n": n})
    except (
        ProgrammingError
    ):  # tabela ainda não criada pelo subscriber: só está aquecendo
        return pd.DataFrame(), None
    except Exception as exc:  # noqa: BLE001 - Postgres fora do ar ou recusando a conexão
        return pd.DataFrame(), exc.__class__.__name__
    df["received_at"] = pd.to_datetime(df["received_at"], utc=True).dt.tz_convert(
        config.DASHBOARD_TZ
    )
    return df, None


def get_json(url, timeout=2):
    """(status HTTP, corpo) ou (None, None) se o serviço não respondeu."""
    try:
        resp = requests.get(url, timeout=timeout)
        is_json = "json" in resp.headers.get("content-type", "")
        return resp.status_code, resp.json() if is_json else resp.text
    except (requests.RequestException, ValueError):
        return None, None


@st.cache_data(ttl=60, show_spinner=False)
def champion_info():
    """Versão `champion` no MLflow: nome da run, limiar (tag) e métricas registradas.

    None se o modelo ou o alias ainda não existem (mesmos códigos de `src/train.py`); qualquer outro
    erro, como o MLflow fora do ar, sobe para quem chamou.
    """
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    try:
        mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    except MlflowException as exc:
        if exc.error_code in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
            return None
        raise
    run = client.get_run(mv.run_id)
    return {
        "version": mv.version,
        "run_name": run.info.run_name,
        "threshold": mv.tags.get("threshold"),
        "metrics": run.data.metrics,
    }


# ---------- formatação (pt-BR) e cores ----------


def num(v, decimals=0):
    s = f"{v:,.{decimals}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def money(v):
    return f"{config.DASHBOARD_CURRENCY} {num(v, 2)}"


def pct(v, decimals=1):
    return f"{num(100 * v, decimals)}%"


@st.cache_data
def _theme_file():
    return tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())["theme"]


def palette():
    """Cores do modo em uso (claro/escuro), lidas do config.toml: a mesma fonte do tema nativo."""
    mode = "dark" if getattr(st.context.theme, "type", "light") == "dark" else "light"
    t = _theme_file()[mode]
    legit, fraud = t["chartCategoricalColors"][:2]
    return {
        "legit": legit,
        "fraud": fraud,
        "ink": t["textColor"],
        "muted": t["grayColor"],
        "rule": t["borderColor"],
    }


def style_fig(fig, height):
    """Mesmo acabamento em todos os gráficos: fundo do tema, grade discreta, tooltips legíveis."""
    c = palette()
    fig.update_layout(
        height=height,
        margin={"l": 56, "r": 16, "t": 32, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Sans, sans-serif", "size": 12, "color": c["muted"]},
        separators=",.",
        hoverlabel={"font": {"family": "IBM Plex Sans, sans-serif", "size": 12}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "x": 0,
            "font": {"color": c["ink"]},
        },
        bargap=0.08,
    )
    # automargin: o Plotly aumenta a margem quando um rótulo ou título de eixo não cabe
    fig.update_xaxes(
        showgrid=False,
        linecolor=c["rule"],
        ticks="outside",
        tickcolor=c["rule"],
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=c["rule"], zeroline=False, linecolor=c["rule"], automargin=True
    )
    return fig


def chart(fig, key):
    st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        key=key,
        config={"displayModeBar": False},
    )


def section(title, caption=None):
    body = f'<div class="fz-section">{html.escape(title)}</div>'
    if caption:
        body += f'<p class="fz-caption">{caption}</p>'
    st.html(body)


def note(textline):
    st.html(f'<p class="fz-caption">{textline}</p>')


def empty_state(title, lines, done=0):
    items = "".join(
        f'<li class="{"done" if i < done else ""}">{line}</li>'
        for i, line in enumerate(lines)
    )
    st.html(f'<div class="fz-empty"><h4>{title}</h4><ol>{items}</ol></div>')


def facts(rows):
    st.html(
        '<dl class="fz-facts">'
        + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
        + "</dl>"
    )


# ---------- cálculos ----------


def decisions(scored, threshold=None):
    """Quadro de decisões. Sem `threshold`, usa a decisão real da API (coluna is_fraud)."""
    if threshold is None:
        pred = scored["is_fraud"].astype(bool)
    else:
        pred = scored["score"] >= threshold
    fraud = scored["label"] == 1
    out = {
        "tp": int((pred & fraud).sum()),
        "fp": int((pred & ~fraud).sum()),
        "fn": int((~pred & fraud).sum()),
        "tn": int((~pred & ~fraud).sum()),
        "tp_amt": float(scored.loc[pred & fraud, "amount"].sum()),
        "fn_amt": float(scored.loc[~pred & fraud, "amount"].sum()),
        "fp_amt": float(scored.loc[pred & ~fraud, "amount"].sum()),
    }
    out["precision"] = out["tp"] / max(out["tp"] + out["fp"], 1)
    out["recall"] = out["tp"] / max(out["tp"] + out["fn"], 1)
    pr = out["precision"] + out["recall"]
    out["f1"] = 2 * out["precision"] * out["recall"] / pr if pr else 0.0
    out["fp_rate"] = out["fp"] / max(out["fp"] + out["tn"], 1)
    out["alerts_per_k"] = 1000 * (out["tp"] + out["fp"]) / max(len(scored), 1)
    return out


def service_status(df, db_error, health):
    """Pílulas do cabeçalho: (classe, nome, detalhe) para API, MLflow, Postgres e fluxo MQTT."""
    pills = []
    if health is None:
        pills.append(("is-down", "API", "fora do ar"))
    elif not health.get("model_loaded"):
        pills.append(("is-warn", "API", "aguardando modelo"))
    else:
        pills.append(("is-ok", "API", f"modelo v{health.get('model_version', '?')}"))
    mlflow_status, _ = get_json(f"{config.MLFLOW_TRACKING_URI}/health")
    pills.append(
        ("is-ok", "MLflow", "ok")
        if mlflow_status == 200
        else ("is-down", "MLflow", "fora do ar")
    )
    pills.append(
        ("is-down", "Postgres", "sem conexão")
        if db_error
        else ("is-ok", "Postgres", "ok")
    )
    if df.empty:
        pills.append(("is-warn", "Fluxo MQTT", "sem transações"))
    else:
        now = pd.Timestamp.now(tz=df["received_at"].dt.tz)
        age = (now - df["received_at"].max()).total_seconds()
        kind = "is-ok" if age < 30 else "is-warn" if age < 120 else "is-down"
        pills.append((kind, "Fluxo MQTT", f"última há {num(age)} s"))
    return pills


def header(pills):
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    chips = "".join(
        f'<span class="fz-pill {k}"><b>{html.escape(name)}</b> {html.escape(detail)}</span>'
        for k, name, detail in pills
    )
    st.html(
        '<div class="fz-header"><div class="fz-brand">FraudaZero'
        "<small>monitor antifraude em tempo real</small></div>"
        f'<div class="fz-pills" role="status">{chips}</div></div>'
    )


# ---------- gráficos ----------


def flow_chart(df):
    ts = df.set_index("received_at").sort_index()
    per_min = pd.DataFrame(
        {
            "tx": ts.resample("1min").size(),
            "alerts": ts["is_fraud"].eq(True).astype(int).resample("1min").sum(),
        }
    ).reset_index()
    # o primeiro e o último minuto da janela estão pela metade: cairiam no gráfico sem motivo
    per_min = per_min.iloc[1:-1]
    # com a stack desligada por horas, a linha viraria um traço no zero: fica só o trecho contínuo mais recente
    idle = per_min["tx"].eq(0)
    long_gap = (
        idle.groupby((~idle).cumsum()).cumsum() > 10
    )  # mais de 10 min sem transações
    if long_gap.any():
        per_min = per_min.loc[long_gap[long_gap].index[-1] + 1 :]
    if len(per_min) < 2:
        note("O gráfico aparece a partir do segundo minuto de fluxo.")
        return
    c = palette()
    # dois painéis com o mesmo eixo de tempo (escalas diferentes: nunca um eixo duplo)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.6, 0.4]
    )
    fig.add_trace(
        go.Scatter(
            x=per_min["received_at"],
            y=per_min["tx"],
            mode="lines",
            name="Transações por minuto",
            line={"color": c["legit"], "width": 2},
            hovertemplate="%{x|%H:%M}<br><b>%{y:,}</b> transações<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=per_min["received_at"],
            y=per_min["alerts"],
            name="Alertas por minuto",
            marker={"color": c["fraud"], "line": {"width": 0}},
            hovertemplate="%{x|%H:%M}<br><b>%{y:,}</b> alertas<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(rangemode="tozero", tickformat=",d", nticks=4)
    if per_min["alerts"].max() <= 4:  # poucos alertas: marcas inteiras (sem "0, 1, 1")
        fig.update_yaxes(dtick=1, row=2, col=1)
    fig.update_xaxes(tickformat="%H:%M")
    chart(style_fig(fig, 300), "flow")


def score_histogram(scored, threshold, key):
    c = palette()
    fig = go.Figure()
    for label, name, color in [
        (0, "Legítimas", c["legit"]),
        (1, "Fraudes", c["fraud"]),
    ]:
        part = scored.loc[scored["label"] == label, "score"]
        fig.add_trace(
            go.Histogram(
                x=part,
                name=f"{name} ({num(len(part))})",
                xbins={"start": 0, "end": 1.0001, "size": 0.025},
                marker={"color": color, "line": {"width": 0}},
                opacity=0.85,
                hovertemplate=f"score %{{x}}<br><b>%{{y:,}}</b> {name.lower()}<extra></extra>",
            )
        )
    fig.add_vline(
        x=threshold,
        line={"color": c["ink"], "width": 1.5, "dash": "dash"},
        annotation={
            "text": f"limiar {num(threshold, 2)}",
            "font": {"color": c["ink"], "size": 12},
        },
        annotation_position="top left" if threshold > 0.8 else "top right",
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="score do modelo", range=[0, 1])
    fig.update_yaxes(title_text="transações (escala log)", type="log", dtick=1)
    chart(style_fig(fig, 300), key)


def matrix_html(d):
    def cell(kind, n, what):
        return (
            f'<div class="{kind}"><span class="n">{num(n)}</span>'
            f'<span class="what">{what}</span></div>'
        )

    return (
        '<div class="fz-matrix" role="table" aria-label="Quadro de decisões">'
        '<div class="head"></div><div class="head">Liberada</div>'
        '<div class="head">Barrada</div><div class="head">Era legítima</div>'
        + cell("", d["tn"], "compras normais liberadas")
        + cell("is-warn", d["fp"], "falsos alarmes")
        + '<div class="head">Era fraude</div>'
        + cell("is-fraud", d["fn"], "fraudes que passaram")
        + cell("is-safe", d["tp"], "fraudes bloqueadas")
        + "</div>"
    )


# ---------- abas ----------


def tab_operation(df, scored, live, threshold):
    st.html(
        '<div class="fz-ledger">'
        '<div class="is-safe"><div class="label">Fraudes bloqueadas</div>'
        f'<div class="value">{money(live["tp_amt"])}</div>'
        f'<div class="sub">{num(live["tp"])} transações barradas pela API</div></div>'
        '<div class="is-fraud"><div class="label">Fraudes que passaram</div>'
        f'<div class="value">{money(live["fn_amt"])}</div>'
        f'<div class="sub">{num(live["fn"])} transações não detectadas</div></div>'
        '<div><div class="label">Clientes legítimos barrados</div>'
        f'<div class="value">{num(live["fp"])}</div>'
        f'<div class="sub">falso alarme em {pct(live["fp_rate"], 3)} das legítimas'
        f" ({money(live['fp_amt'])} retidos)</div></div>"
        '<div><div class="label">Alertas a cada mil transações</div>'
        f'<div class="value">{num(live["alerts_per_k"], 1)}</div>'
        f'<div class="sub">limiar da API em {num(threshold, 4)}</div></div>'
        "</div>"
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        section(
            "Fluxo por minuto",
            "Transações recebidas pelo MQTT e alertas emitidos pela API.",
        )
        flow_chart(df)
    with right:
        section(
            "Distribuição dos scores",
            "Transações por faixa de score; a linha tracejada é o limiar da API.",
        )
        score_histogram(scored, threshold, "hist-live")

    section(
        "Últimas transações suspeitas",
        "Marcadas como fraude pela API, da mais recente para a mais antiga.",
    )
    alerts = scored[scored["is_fraud"].astype(bool)].head(25)
    if alerts.empty:
        note("Nenhum alerta nesta janela. Aumente a janela ou aguarde o fluxo.")
        return
    risk = pd.cut(
        alerts["score"], [-1, 0.7, 0.9, 2], labels=["moderado", "alto", "muito alto"]
    )
    table = pd.DataFrame(
        {
            "Recebida": alerts["received_at"].dt.tz_localize(None),
            "Transação": alerts["tx_id"],
            "Valor": alerts["amount"].map(money),
            "Score": alerts["score"],
            "Risco": risk.astype(str),
            "Resultado": alerts["label"].map(
                {1: "▲ fraude confirmada", 0: "○ falso alarme"}
            ),
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Recebida": st.column_config.DatetimeColumn(format="DD/MM HH:mm:ss"),
            "Valor": st.column_config.TextColumn(),
            "Score": st.column_config.ProgressColumn(
                format="%.2f", min_value=0.0, max_value=1.0
            ),
        },
    )


def tab_model(scored, live, api_threshold, mlflow_up):
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        section(
            "Simulador de limiar",
            "Mude o limiar e veja o que teria acontecido nesta mesma janela."
            " A API continua com o limiar dela.",
        )
        threshold = st.slider(
            "Limiar de decisão (score ≥ limiar → fraude)",
            0.0,
            1.0,
            float(api_threshold),
            0.01,
            key="sim-threshold",
        )
        sim = decisions(scored, threshold)
        note(
            f"Com o limiar {num(threshold, 2)}: <b>{sim['tp'] - live['tp']:+d}</b> fraudes "
            f"bloqueadas e <b>{sim['fp'] - live['fp']:+d}</b> falsos alarmes em relação à API "
            f"({num(api_threshold, 4)}). Precisão {pct(sim['precision'])}, "
            f"recall {pct(sim['recall'])}, F1 {num(sim['f1'], 3)}."
        )
        st.html(matrix_html(sim))
        section("Onde o limiar corta")
        score_histogram(scored, threshold, "hist-sim")
    with right:
        section(
            "Modelo em produção",
            "Métricas registradas no MLflow na escolha do campeão e no teste final.",
        )
        try:
            # o cliente do MLflow insiste por minutos com o servidor fora; o /health (2 s) decide antes
            if not mlflow_up:
                raise ConnectionError("MLflow não respondeu ao /health")
            info = champion_info()
        except Exception as exc:  # noqa: BLE001 - MLflow fora do ar ou com erro
            info = None
            empty_state(
                "Sem resposta do MLflow",
                [
                    f"Erro ao consultar o registro: <code>{html.escape(exc.__class__.__name__)}</code>.",
                    "Confira com <code>docker compose ps mlflow</code> e <code>make logs</code>.",
                ],
            )
        else:
            if info is None:
                empty_state(
                    "Modelo ainda não registrado no MLflow",
                    [
                        "A DAG <b>fraudazero_pipeline</b> treina e registra o campeão"
                        " (20 a 40 min na primeira vez, conforme a máquina).",
                        "Acompanhe as tarefas no Airflow, em localhost:8080.",
                    ],
                )
        live_pr = (
            average_precision_score(scored["label"], scored["score"])
            if scored["label"].nunique() == 2
            else None
        )
        rows = []
        if info:
            rows.append(
                (
                    "Versão do modelo",
                    f"v{info['version']} ({html.escape(info['run_name'])})",
                )
            )
            tag = info["threshold"]
            rows.append(
                (
                    "Limiar gravado no modelo",
                    num(float(tag), 6) if tag else "0,5 (padrão)",
                )
            )
            for key, label, fmt in MODEL_METRICS:
                if key in info["metrics"]:
                    value = fmt.format(info["metrics"][key]).replace(".", ",")
                    rows.append((label, value))
        rows.append(
            (
                "PR-AUC ao vivo (janela atual)",
                num(live_pr, 3) if live_pr is not None else "aguardando fraudes",
            )
        )
        rows.append(("Precisão ao vivo", pct(live["precision"])))
        rows.append(("Recall ao vivo", pct(live["recall"])))
        facts(rows)
        st.html(
            '<p class="fz-note">O rótulo das transações vem da base histórica e serve só'
            " para medir; ele nunca entra no modelo.</p>"
        )


def tab_infra(df, db_error, health, pills):
    left, right = st.columns([1, 1.2], gap="large")
    _, airflow = get_json(f"{config.AIRFLOW_URL}/health")
    scheduler = (
        airflow.get("scheduler", {}).get("status")
        if isinstance(airflow, dict)
        else None
    )
    with left:
        section("Serviços")
        rows = [(html.escape(name), html.escape(detail)) for _, name, detail in pills]
        rows.append(
            ("Airflow", f"scheduler {scheduler}" if scheduler else "fora do ar")
        )
        if health:
            rows.append(
                ("Limiar em uso pela API", num(health.get("threshold") or 0.5, 6))
            )
        rows.append(("Transações sem score na janela", pct(df["score"].isna().mean())))
        rows.append(("Transações lidas do banco", num(len(df))))
        facts(rows)
        st.html(
            '<p class="fz-note">Transações sem score (API fora do ar ou sem modelo) são'
            " repontuadas pelo subscriber a cada 30 s.</p>"
        )
    with right:
        section(
            "Latência da inferência",
            "Tempo da chamada subscriber → API /predict, mediana e p95 por minuto.",
        )
        lat = df.dropna(subset=["latency_ms"]).set_index("received_at").sort_index()
        lat = lat["latency_ms"]
        gaps = lat.index.to_series().diff() > pd.Timedelta(
            minutes=10
        )  # stack desligada
        if gaps.any():  # só o trecho contínuo mais recente, como no fluxo por minuto
            lat = lat[lat.index >= gaps[gaps].index[-1]]
        if len(lat) < 2:
            note("Ainda sem medições de latência.")
            return
        per_min = pd.DataFrame(
            {
                "mediana": lat.resample("1min").median(),
                "p95": lat.resample("1min").quantile(0.95),
            }
        )
        c = palette()
        fig = go.Figure()
        for col, color, width in [("mediana", c["legit"], 2), ("p95", c["muted"], 1.5)]:
            fig.add_trace(
                go.Scatter(
                    x=per_min.index,
                    y=per_min[col],
                    mode="lines",
                    name=col,
                    line={"color": color, "width": width},
                    hovertemplate=f"%{{x|%H:%M}}<br>{col}: <b>%{{y:,.1f}} ms</b><extra></extra>",
                )
            )
        fig.update_yaxes(title_text="ms", rangemode="tozero")
        fig.update_xaxes(tickformat="%H:%M")
        chart(style_fig(fig, 260), "latency")


# ---------- página ----------


@st.fragment(run_every=5)
def page():
    df, db_error = load_transactions(
        WINDOWS.get(st.session_state.get("window") or "5 mil", 5000)
    )
    _, health = get_json(f"{config.API_URL}/health")
    health = health if isinstance(health, dict) else None
    api_threshold = float((health or {}).get("threshold") or 0.5)
    pills = service_status(df, db_error, health)
    header(pills)

    if db_error:
        empty_state(
            "Sem conexão com o Postgres",
            [
                f"Erro ao ler a tabela <b>transactions</b>: <code>{html.escape(db_error)}</code>.",
                "Confira com <code>docker compose ps postgres</code> e <code>make logs</code>.",
            ],
        )
        st.html('<p class="fz-note">A página tenta de novo a cada 5 segundos.</p>')
        return
    if df.empty:
        empty_state(
            "Aquecendo: ainda não chegou nenhuma transação",
            [
                "O Airflow prepara os dados (tarefa <b>prepare</b> da DAG fraudazero_pipeline).",
                "O simulador do sistema embarcado começa a publicar no MQTT.",
                "O subscriber pontua cada transação na API e grava no Postgres.",
            ],
        )
        st.html(
            '<p class="fz-note">A página se atualiza sozinha a cada 5 segundos.</p>'
        )
        return

    scored = df.dropna(subset=["score", "label"]).copy()
    scored["label"] = scored["label"].astype(int)
    scored["amount"] = scored["amount"].fillna(0.0)
    live = decisions(scored)

    if scored.empty:
        empty_state(
            "Transações chegando, ainda sem score",
            [
                "O simulador já está publicando e o Postgres está gravando.",
                "A API ainda não tem modelo: a DAG está treinando (veja o Airflow).",
                "Quando o modelo carregar, o subscriber repontua tudo em até 30 s.",
            ],
            done=1,
        )
        return

    st.html(
        f'<p class="fz-bulletin">Nas últimas <strong>{num(len(df))}</strong> transações,'
        f' o modelo barrou <span class="is-safe">{num(live["tp"])} fraudes'
        f" ({money(live['tp_amt'])})</span>, deixou passar"
        f' <span class="is-fraud">{num(live["fn"])} ({money(live["fn_amt"])})</span>'
        f" e bloqueou <strong>{num(live['fp'])}</strong> compras legítimas por engano.</p>"
    )
    first, last = df["received_at"].min(), df["received_at"].max()
    st.html(
        f'<p class="fz-note">De {first:%d/%m %H:%M} a {last:%H:%M:%S}'
        f" ({config.DASHBOARD_TZ}), valores na moeda da base de dados."
        " A página se atualiza a cada 5 s.</p>"
    )
    st.segmented_control(
        "Janela de análise",
        list(WINDOWS),
        default="5 mil",
        key="window",
        help="Quantas transações recentes entram nos indicadores e gráficos.",
    )

    operation, model, infra = st.tabs(
        ["Operação ao vivo", "Modelo e limiar", "Infraestrutura"]
    )
    with operation:
        tab_operation(df, scored, live, api_threshold)
    with model:
        tab_model(
            scored,
            live,
            api_threshold,
            ("is-down", "MLflow", "fora do ar") not in pills,
        )
    with infra:
        tab_infra(df, db_error, health, pills)


page()
