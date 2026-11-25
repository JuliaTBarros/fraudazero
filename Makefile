.PHONY: up down logs reset train check test test-unit fmt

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

fmt:
	ruff format .
