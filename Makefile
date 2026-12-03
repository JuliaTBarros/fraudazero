.PHONY: up down logs reset train check test test-unit verify learning-curve mlflow-artifacts notebooks fmt

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f --tail=100

reset:
	docker compose down -v

train:
	docker compose exec airflow airflow dags trigger fraudazero_pipeline

check:
	docker compose config -q && echo "docker-compose.yml ok"

test:
	python -m pytest -q tests

test-unit:  # testes unitários dentro da imagem (mesma pilha de ML da API), sem depender do .venv local
	docker compose run --rm --no-deps -v ./tests:/app/tests api python -m pytest -q tests/test_unit.py

verify:  # checklist PASS/FAIL da stack rodando (API, inferência, MQTT -> Postgres, MLflow, Airflow, dashboard)
	python scripts/verify_e2e.py

# Comandos de treino/relatório dentro do contêiner do Airflow (venv do treino, dataset e MLflow já acessíveis)
TRAIN_EXEC = docker compose exec airflow bash -c

learning-curve:  # A9: reports/figs/a9_curva_aprendizado.{png,csv} + run no experimento `diagnostico` (~10 min)
	$(TRAIN_EXEC) "cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train learning_curve"

mlflow-artifacts:  # completa runs antigas com curva ROC, importância das variáveis e figuras da otimização (sem retreinar)
	$(TRAIN_EXEC) "cd /opt/project && PYTHONPATH=/opt/project /opt/train-venv/bin/python -m src.train backfill_artifacts"

notebooks:  # executa os notebooks e salva em reports/notebooks/*.html (o 03 precisa das runs de `comparacao` no MLflow)
	$(TRAIN_EXEC) "cd /opt/project && for nb in notebooks/0*.ipynb; do \
	  PYTHONPATH=/opt/project /opt/train-venv/bin/jupyter nbconvert --to html --execute \
	  --ExecutePreprocessor.timeout=-1 --output-dir reports/notebooks \$$nb || echo \"FALHOU: \$$nb\"; done"

fmt:
	ruff format .
