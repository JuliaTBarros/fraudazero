"""Consome transações do MQTT, pontua via API e persiste no Postgres."""

import json
import threading
import time

import paho.mqtt.client as mqtt
import requests
from sqlalchemy import create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError

from src.common import config
from src.common.schema import FEATURES

DDL = """
CREATE TABLE IF NOT EXISTS transactions (
    tx_id TEXT PRIMARY KEY,
    received_at TIMESTAMPTZ DEFAULT now(),
    features JSONB,
    label INT,
    score DOUBLE PRECISION,
    is_fraud BOOLEAN,
    latency_ms DOUBLE PRECISION
);
-- o dashboard e o monitor leem sempre as transações mais recentes
CREATE INDEX IF NOT EXISTS idx_transactions_received_at ON transactions (received_at DESC)
"""

INSERT = text(
    """
    INSERT INTO transactions (tx_id, features, label, score, is_fraud, latency_ms)
    VALUES (:tx_id, CAST(:features AS JSONB), :label, :score, :is_fraud, :latency_ms)
    ON CONFLICT (tx_id) DO NOTHING
    """
)


RESCORE = text(
    """
    SELECT tx_id, features FROM transactions
    WHERE score IS NULL AND received_at > now() - interval '1 day'
    ORDER BY received_at LIMIT 200
    """
)
UPDATE = text(
    "UPDATE transactions SET score = :score, is_fraud = :is_fraud, latency_ms = :latency_ms"
    " WHERE tx_id = :tx_id AND score IS NULL"
)
RESCORE_EVERY_S = 30
http = (
    requests.Session()
)  # conexão reaproveitada com a API (sem novo handshake TCP por transação)


DB_RETRY_S = 3  # espera entre tentativas de gravar com o Postgres fora do ar


def save(engine, row):
    """Grava a transação. Com o Postgres fora do ar, tenta de novo até ele voltar.

    Bloqueia o callback de propósito: o loop do paho não cai e a mensagem não é perdida (o PUBACK só
    sai depois da gravação; se a conexão MQTT cair nesse meio-tempo, a sessão persistente faz o broker
    reentregar, e o ON CONFLICT ignora a cópia). Erro que não é de conexão (dado inválido) não se
    resolve esperando: registra no log e descarta, para não travar o fluxo.
    """
    while True:
        try:
            with engine.begin() as conn:
                conn.execute(INSERT, row)
            return True
        except (OperationalError, InterfaceError) as exc:
            print(
                f"Postgres indisponível ao gravar {row['tx_id']} ({type(exc).__name__});"
                f" tentando de novo em {DB_RETRY_S}s",
                flush=True,
            )
            time.sleep(DB_RETRY_S)
        except SQLAlchemyError as exc:
            print(f"Transação {row['tx_id']} descartada ({exc})", flush=True)
            return False


def connect_db():
    engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)
    while True:
        try:
            with engine.begin() as conn:
                conn.execute(text(DDL))
            return engine
        except Exception as exc:  # noqa: BLE001 - Postgres ainda subindo: tenta de novo
            print(f"Postgres indisponível ({exc}); tentando de novo em 3s", flush=True)
            time.sleep(3)


def score(features, session=http):
    """Chama a API. Retorna (score, is_fraud, latency_ms) ou (None, None, None) se a API falhar."""
    start = time.perf_counter()
    try:
        resp = session.post(
            f"{config.API_URL}/predict", json={"features": features}, timeout=5
        )
        resp.raise_for_status()
        body = resp.json()
        return body["score"], body["is_fraud"], (time.perf_counter() - start) * 1000
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"Falha ao pontuar: {exc}", flush=True)
        return None, None, None


def rescore_loop(engine):
    """Repontua as transações gravadas sem score (API fora do ar ou modelo ainda não registrado).

    Assim nenhuma transação fica sem previsão depois que a API volta; roda numa thread própria,
    com sessão HTTP própria (requests.Session não é thread-safe).
    """
    session = requests.Session()
    while True:
        time.sleep(RESCORE_EVERY_S)
        try:
            with engine.connect() as conn:
                pending = conn.execute(RESCORE).all()
            done = 0
            for tx_id, features in pending:
                sc, is_fraud, latency = score(features, session)
                if sc is None:
                    break  # API ainda indisponível: tenta na próxima rodada
                with engine.begin() as conn:
                    conn.execute(
                        UPDATE,
                        {
                            "tx_id": tx_id,
                            "score": sc,
                            "is_fraud": is_fraud,
                            "latency_ms": latency,
                        },
                    )
                done += 1
            if done:
                print(f"Repontuadas {done} transações sem score", flush=True)
        except Exception as exc:  # noqa: BLE001 - nunca derruba o subscriber
            print(f"Falha na repontuação: {exc}", flush=True)


def on_connect(client, userdata, flags, reason_code, properties):
    print(
        f"Conectado ao broker ({reason_code}); assinando {config.MQTT_TOPIC}",
        flush=True,
    )
    client.subscribe(config.MQTT_TOPIC, qos=1)


def on_message(client, engine, msg):
    try:
        payload = json.loads(msg.payload)
        features = payload["features"]
        tx_id = payload["tx_id"]
    except (
        ValueError,
        KeyError,
        TypeError,
    ) as exc:  # mensagem fora do contrato: descarta e segue
        print(
            f"Mensagem inválida descartada ({exc}): {msg.payload[:200]!r}", flush=True
        )
        return
    # Sem todas as features numéricas a API responde 422 e a linha ficaria sem score para sempre,
    # travando o rescore_loop (que para na primeira falha). Descarta já na entrada.
    if not isinstance(features, dict) or any(
        not isinstance(features.get(f), (int, float)) for f in FEATURES
    ):
        print(f"Mensagem sem as features do contrato descartada: {tx_id}", flush=True)
        return
    sc, is_fraud, latency = score(features)
    save(
        engine,
        {
            "tx_id": tx_id,
            "features": json.dumps(features),
            "label": payload.get("label"),
            "score": sc,
            "is_fraud": is_fraud,
            "latency_ms": latency,
        },
    )


def main():
    engine = connect_db()
    threading.Thread(target=rescore_loop, args=(engine,), daemon=True).start()
    # Sessão persistente (clean_session=False + client_id fixo): se o subscriber reiniciar, o broker
    # guarda as mensagens QoS 1 publicadas nesse meio-tempo e as entrega na reconexão.
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="fraudazero-subscriber",
        clean_session=False,
        userdata=engine,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    while True:
        try:
            client.connect(config.MQTT_HOST, config.MQTT_PORT)
            break
        except Exception as exc:  # noqa: BLE001 - broker ainda subindo: tenta de novo
            print(f"Broker indisponível ({exc}); tentando de novo em 3s", flush=True)
            time.sleep(3)
    client.loop_forever()


if __name__ == "__main__":
    main()
