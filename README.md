# FraudaZero

**Detecção de fraude em transações de cartão em tempo real**, com pipeline completo de MLOps: sistema embarcado simulado → MQTT → Postgres → Airflow → MLflow → API de inferência → dashboard, tudo conteinerizado.

Projeto da disciplina Aprendizado de Máquina (CESAR School, 2026.6, unidade 2a).

## Equipe

| Nome e sobrenome | GitHub |
|---|---|
| Irvin Amilcar | [@IrvinAmilcar](https://github.com/IrvinAmilcar) |
| Jeronimo Rossi | [@Jeraross](https://github.com/Jeraross) |
| Julia Torres de Barros | [@JuliaTBarros](https://github.com/JuliaTBarros) |
| Matheus Martins Veríssimo | [@MatheusMV05](https://github.com/MatheusMV05) |
| Vinícius José Matias Marques | [@vinimarques7](https://github.com/vinimarques7) |

## Descrição

O FraudaZero recebe transações por MQTT (publicadas por um simulador que reproduz o fluxo de um sistema embarcado), pontua cada uma com um modelo de aprendizado de máquina servido por API e exibe indicadores, previsões e métricas em um dashboard em tempo real. O Airflow orquestra a preparação dos dados e o treino, e o MLflow registra experimentos e versiona o modelo.

- **Dados:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB/Kaggle): ~285 mil transações, 0,17% de fraudes. Os primeiros 80% (por `Time`) formam o *bootstrap dataset*; os últimos 20% viram o fluxo simulado.
- **Modelos:** baseline (regressão logística) e comparação entre KNN, Árvore de Decisão, Random Forest, AdaBoost e MLP, com validação temporal e estratificada e otimização de hiperparâmetros.
- **Site do projeto:** <https://sites.google.com/view/fraudazero>
- **Relatório (formato SBC):** [`reports/`](reports/) · resultados finais com a origem de cada número: [`reports/resultados.md`](reports/resultados.md) · notebooks executados, com todas as saídas e legíveis direto no GitHub: [`reports/notebooks/`](reports/notebooks/)

## Arquitetura

```mermaid
flowchart LR
    SIM[Simulador<br/>embedded/] -->|MQTT| MQ[Mosquitto]
    MQ --> SUB[Subscriber]
    SUB -->|/predict| API[API FastAPI]
    SUB --> PG[(Postgres)]
    PG -->|monitor| AF[Airflow<br/>DAG de treino]
    AF --> ML[MLflow<br/>experimentos e modelo]
    ML --> API
    API --> DASH[Dashboard<br/>Streamlit]
    PG --> DASH
```

## Como executar

**Pré-requisitos:** Docker com Docker Compose v2 (Windows: Docker Desktop com WSL2), ~8 GB de RAM livres e `make` (no Windows, use o WSL ou rode os comandos `docker compose` equivalentes).

1. Clone o repositório:
   ```bash
   git clone <url-do-repositorio> && cd fraudazero
   ```
2. Baixe o dataset do Kaggle e salve como `data/raw/creditcard.csv` (o arquivo não é versionado). O download público abaixo não precisa de login (~70 MB):

   **macOS / Linux**
   ```bash
   curl -L -o data/raw/creditcard.zip https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud
   unzip -o data/raw/creditcard.zip -d data/raw && rm data/raw/creditcard.zip
   ```

   **Windows (PowerShell)**
   ```powershell
   curl.exe -L -o data\raw\creditcard.zip https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud
   Expand-Archive -Force data\raw\creditcard.zip data\raw; Remove-Item data\raw\creditcard.zip
   ```

   Alternativa com a CLI do Kaggle (precisa de `~/.kaggle/kaggle.json`): `kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip`
3. Suba toda a solução com um único comando:
   ```bash
   make up        # ou: docker compose up --build -d
   ```
   No Windows sem `make` (PowerShell ou CMD), use direto `docker compose up --build -d`. Os demais alvos do `Makefile` são só atalhos para comandos `docker compose`.
4. A DAG `fraudazero_pipeline` roda sozinha na primeira inicialização:

   `ingest` → `prepare` → `baseline` → `final` → `reload_api`

   - Em ~3 minutos o baseline (regressão logística) já está registrado e servido pela API, e o simulador começa a publicar.
   - Em 20 a 40 minutos, conforme a máquina, a tarefa `final` termina de treinar o modelo campeão (Random Forest otimizada, parâmetros em `src/best_params.json`), move o alias `champion` e a API passa a usá-lo com o limiar escolhido na validação (0,468518, gravado como tag da versão do modelo). A API também confere sozinha, a cada minuto, se o `champion` mudou.
   - A DAG é diária e idempotente: nas execuções seguintes, cada etapa pula o que já está feito (para refazer tudo, `FORCE_RETRAIN=1` no `.env` e `make up`).
   - A DAG `fraudazero_monitor` roda de hora em hora e registra no MLflow (experimento `monitoramento`) as métricas ao vivo das transações pontuadas.

   Para disparar de novo: `make train`.

| Serviço | Endereço |
|---|---|
| Dashboard | http://localhost:8501 |
| API (docs) | http://localhost:8000/docs |
| Airflow | http://localhost:8080 (usuário e senha: `admin`; porta configurável por `AIRFLOW_PORT` no `.env`) |
| MLflow | http://localhost:5001 |
| Postgres | `localhost:5433` (usuário e senha: `fraudazero`) |
| Broker MQTT | `localhost:1883` |

Outros comandos: `make logs`, `make down`, `make reset` (apaga os volumes e recomeça), `make test` (smoke test com os serviços de pé) e `make test-unit` (testes unitários dentro do contêiner).

Para conferir a stack inteira (API, inferência, MQTT → Postgres, MLflow, Airflow e dashboard): `make verify` (ou `python scripts/verify_e2e.py`). Roteiro da apresentação: [`docs/DEMO.md`](docs/DEMO.md).

### Reproduzir os experimentos do relatório

A DAG `fraudazero_pipeline` sobe o baseline e o campeão, mas não refaz a comparação de modelos nem a otimização (são horas de CPU). Num clone limpo, com os serviços de pé, um comando reproduz tudo o que o relatório cita:

```bash
make experiments   # ou: docker compose exec airflow airflow dags trigger fraudazero_experiments
```

A DAG manual `fraudazero_experiments` roda, em ordem (~4 a 5 h no total; acompanhe no Airflow):

| Etapa | O que gera |
|---|---|
| `compare` | A6: uma run por modelo no experimento `comparacao` do MLflow |
| `tune` | A7: buscas Optuna TPE e Random Search no experimento `otimizacao` e figuras `opt_*` |
| `stream_test` | A8: teste final do `champion` no `stream.csv` (métricas `stream_*` na run do campeão) |
| `learning_curve` | A9: `reports/figs/a9_curva_aprendizado.{png,csv}` e run no experimento `diagnostico` |
| `notebooks` | `reports/notebooks/*.ipynb` (com saídas) e `*.html`, incluindo o 03 e o 04 |

Para rodar só algumas etapas: `docker compose exec airflow airflow dags trigger fraudazero_experiments --conf '{"steps": "learning_curve notebooks"}'`. A `tune` não altera `src/best_params.json` (a configuração do campeão já escolhida): ela só informa se a busca reproduziu os mesmos parâmetros.

Atalhos para etapas avulsas:

| Comando | O que faz | Sem `make` (PowerShell) |
|---|---|---|
| `make learning-curve` | Só a curva de aprendizado (A9, ~40 min) | `docker compose exec airflow bash -c 'cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train learning_curve'` |
| `make notebooks` | Só executa e exporta os notebooks | `docker compose exec airflow bash -c 'cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train notebooks'` |
| `make mlflow-artifacts` | Completa runs antigas com curva ROC e importância das variáveis, sem retreinar | `docker compose exec airflow bash -c 'cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train backfill_artifacts'` |

## Ambiente de desenvolvimento

Os serviços rodam no Docker. Localmente, cada integrante só precisa de Python 3.11 e de um `.venv` com as ferramentas de desenvolvimento (`ruff`, `pytest`, `nbstripout`). O hook do Claude Code formata os `.py` usando o `ruff` desse `.venv`.

### macOS

```bash
brew install python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install ruff pytest nbstripout requests
nbstripout --install
```

No macOS com [Colima](https://github.com/abiosoft/colima) em vez do Docker Desktop, dê memória suficiente à VM: `colima start --memory 6 --cpu 4`.

### Linux (Debian/Ubuntu)

```bash
sudo apt install python3.11 python3.11-venv
python3.11 -m venv .venv
source .venv/bin/activate
pip install ruff pytest nbstripout requests
nbstripout --install
sudo chown -R 50000:0 data mlruns reports   # permite que o Airflow escreva em data/, mlruns/ e reports/
```

### Windows (PowerShell)

```powershell
winget install Python.Python.3.11
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # se bloquear: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install ruff pytest nbstripout requests
nbstripout --install
```

No Windows, use o Docker Desktop com o backend WSL2 e dê a ele pelo menos 6 GB de RAM (Settings → Resources, ou `.wslconfig`).

`nbstripout --install` precisa ser rodado **em cada clone**, porque ele grava a configuração em `.git/config`, que não é versionado.

## Estrutura do repositório

```
├── data/            # dados (raw, processed, stream) — não versionados
├── notebooks/       # EDA e experimentos
├── src/             # código de treino (CLI) e configuração compartilhada
├── embedded/        # simulador do sistema embarcado
├── subscriber/      # consumidor MQTT que pontua e persiste
├── dags/            # DAG do Apache Airflow
├── api/             # API de inferência
├── app/             # dashboard
├── mlruns/          # artefatos do MLflow
├── docker/          # Dockerfile do Airflow, init do Postgres, config do Mosquitto
├── reports/         # relatório em PDF (formato SBC)
├── tests/           # smoke test
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Problemas comuns

- **Porta em uso:** altere o mapeamento de portas no `docker-compose.yml` (ex.: Postgres local ocupando a 5432 é a razão de usarmos 5433). A 8080 do Airflow costuma estar ocupada por outros projetos: crie um `.env` (copiando o `.env.example`) com `AIRFLOW_PORT=8081` e rode `make up` de novo; o Airflow fica em http://localhost:8081 (o `make verify` lê a mesma variável do `.env`).
- **Dashboard vazio:** confira se o dataset está em `data/raw/creditcard.csv` e se a DAG rodou com sucesso no Airflow; o simulador só publica depois que `data/stream/stream.csv` existe.
- **API responde 503:** o modelo ainda não foi registrado; aguarde a DAG ou rode `make train`.
- **Demo com mais fraudes na tela:** com o padrão (`SIM_INTERVAL_S=0.5`, 2 transações/s) aparece em média uma fraude a cada ~6 min, porque o fluxo tem 0,13% de fraudes. Para a apresentação, use `SIM_INTERVAL_S=0.05` no `.env` (~20 transações/s, uma fraude a cada ~40 s) e `make up`.
- **Transações sem score:** se a API ficou fora do ar, o subscriber grava a transação sem score e a repontua sozinho a cada 30 s quando a API volta.
- **Limiar da API:** por padrão vem da tag `threshold` do modelo campeão. Para testar outro ponto de operação, defina `FRAUD_THRESHOLD` no `.env` e rode `make up` de novo.
- **macOS, `Resource deadlock avoided` (Postgres sem os bancos `mlflow`/`airflow`, ou `ingest` falhando ao ler o CSV):** o projeto está numa pasta sincronizada pelo iCloud (Mesa e Documentos), que tira os arquivos do disco e quebra a leitura pelos contêineres e o próprio `.git`. Clone fora do iCloud (ex.: `~/dev/FraudaZero`) e rode `make reset && make up`.
- **Linux, erro de permissão em `data/` ou `reports/`:** `sudo chown -R 50000:0 data mlruns reports`.
- **Recomeçar do zero:** `make reset && make up`.
