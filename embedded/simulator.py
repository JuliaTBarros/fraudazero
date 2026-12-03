"""Simulador do sistema embarcado: reproduz o fluxo `data/stream/stream.csv` publicando no MQTT."""

import json
import os
import time
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

from src.common import config
from src.common.schema import FEATURES, TARGET

STREAM = Path(config.DATA_DIR) / "stream" / "stream.csv"
INTERVAL = float(os.getenv("SIM_INTERVAL_S", "0.5"))


def make_payload(run_id, lap, i, row):
    """Mensagem do contrato MQTT.

    O `tx_id` leva o identificador da execução (`run_id`): se o contêiner reiniciar, o fluxo recomeça
    do início com ids novos, em vez de repetir `tx-0-0`, que o subscriber descartaria (ON CONFLICT DO NOTHING).
    """
    return {
        "tx_id": f"tx-{run_id}-{lap}-{i}",
        "ts": time.time(),
        "features": {f: float(row[f]) for f in FEATURES},
        "label": int(row[TARGET]),
    }


def connect():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    while True:
        try:
            client.connect(config.MQTT_HOST, config.MQTT_PORT)
            break
        except Exception as exc:  # noqa: BLE001 - broker ainda subindo: tenta de novo
            print(f"Broker indisponível ({exc}); tentando de novo em 3s", flush=True)
            time.sleep(3)
    client.loop_start()
    return client


def main():
    while not STREAM.exists():  # o arquivo é gerado pela DAG (tarefa `prepare`)
        print(f"Aguardando {STREAM} (rode a DAG no Airflow)...", flush=True)
        time.sleep(10)

    rows = pd.read_csv(STREAM).to_dict("records")
    client = connect()
    run_id = int(time.time())
    print(
        f"Publicando {len(rows)} transações a cada {INTERVAL}s (execução {run_id})",
        flush=True,
    )

    lap = 0
    while True:  # ao acabar o arquivo, recomeça (tx_id inclui o número da volta)
        for i, row in enumerate(rows):
            payload = make_payload(run_id, lap, i, row)
            client.publish(config.MQTT_TOPIC, json.dumps(payload), qos=1)
            time.sleep(INTERVAL)
        lap += 1


if __name__ == "__main__":
    main()
