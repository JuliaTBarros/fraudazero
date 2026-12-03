"""Configuração compartilhada: tudo vem de variáveis de ambiente, com padrões para o Docker Compose."""

import os

MQTT_HOST = os.getenv("MQTT_HOST", "mosquitto")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_TOPIC = os.getenv("MQTT_TOPIC", "fraudazero/transactions")

API_URL = os.getenv("API_URL", "http://api:8000")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://fraudazero:fraudazero@postgres:5432/fraudazero",
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "fraudazero")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
# Vazio/ausente = a API usa a tag `threshold` da versão do modelo (limiar da A8). Definido = sobrescreve.
FRAUD_THRESHOLD = (
    float(os.environ["FRAUD_THRESHOLD"]) if os.getenv("FRAUD_THRESHOLD") else None
)

DATA_DIR = os.getenv("DATA_DIR", "data")

# Dashboard: Airflow (painel de saúde), moeda dos valores e fuso horário exibido.
# A base (ULB/Kaggle) é de cartões europeus; o símbolo é só de exibição.
AIRFLOW_URL = os.getenv("AIRFLOW_URL", "http://airflow:8080")
DASHBOARD_CURRENCY = os.getenv("DASHBOARD_CURRENCY", "€")
DASHBOARD_TZ = os.getenv("DASHBOARD_TZ", "America/Recife")
