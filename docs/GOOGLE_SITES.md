# Roteiro do Google Sites do FraudaZero

A especificação pede o link do Google Sites no `README.md` (seção 6, item 4). Este é o conteúdo sugerido, página por página, com os textos e as figuras que já existem no repositório. Os números vêm de [`reports/resultados.md`](../reports/resultados.md); não use outros.

**Como criar:** sites.google.com → em branco → nome "FraudaZero". Publique com acesso "Qualquer pessoa com o link" (ou restrito ao domínio da CESAR School, se o professor tiver conta lá). Depois cole o link no README, no lugar do TODO de "Site do projeto".

## Página 1 — Início

- **Título:** FraudaZero — detecção de fraude em cartão em tempo real
- **Subtítulo:** projeto da disciplina Aprendizado de Máquina, CESAR School, 2026.6
- **Parágrafo:** O FraudaZero recebe transações de cartão de um sistema embarcado simulado por MQTT, pontua cada uma com um modelo de aprendizado de máquina servido por API e mostra alertas, métricas e a saúde da solução num dashboard em tempo real. Todo o ciclo (dados, treino, rastreamento de experimentos, implantação e monitoramento) roda com um único comando em Docker Compose.
- **Três números em destaque** (do teste final no stream, nunca visto no treino): PR-AUC 0,789 · 71% das fraudes detectadas · 96% de precisão nos alertas (2 falsos alarmes em ~57 mil transações).
- **Botões:** "Repositório no GitHub" (https://github.com/JuliaTBarros/fraudazero) e "Relatório (PDF)" (link do PDF em `reports/` quando estiver pronto).

## Página 2 — Problema e dados

- Fraudes são raras: 492 em 284.807 transações (0,17%). Um modelo que diz "nunca é fraude" acerta 99,8% e não serve para nada; por isso a métrica principal é a PR-AUC, não a acurácia.
- Base: Credit Card Fraud Detection (ULB/Kaggle), ~48 horas de transações, variáveis anonimizadas por PCA.
- Divisão no tempo: os primeiros 80% (por `Time`) são o *bootstrap dataset* de treino; os últimos 20% viram o fluxo publicado pelo simulador.
- **Figuras:** `reports/figs/eda_01_classes.png`, `eda_02_amount.png`, `eda_04_hora_do_dia.png` (uma frase de leitura abaixo de cada uma, como no notebook 01).

## Página 3 — Arquitetura

- **Diagrama:** exporte o diagrama mermaid do README (por exemplo em mermaid.live → PNG) e insira aqui.
- Um parágrafo curto por componente: simulador do sistema embarcado (`embedded/`) → broker MQTT (Mosquitto) → subscriber (pontua via API e grava no Postgres) → Airflow (ingestão, preparação, treino, monitoramento) → MLflow (experimentos e registro do modelo) → API FastAPI (`/predict`) → dashboard Streamlit.
- Frase de fechamento: tudo sobe com `docker compose up --build -d`.

## Página 4 — Modelagem e resultados

- **Protocolo:** desenvolvimento (5-fold estratificado e temporal, otimização), holdout temporal (escolha do modelo e do limiar) e stream (teste final, uma única vez). Leave-One-Out não se aplica (seriam 227 mil treinos e não há métrica por fold).
- **Comparação:** tabela resumida da seção 5 de `resultados.md` (Random Forest, logística, MLP, KNN, AdaBoost, Árvore) e a figura `cmp_03_curvas_pr.png`.
- **Achado principal:** o k-fold embaralhado superestima os modelos flexíveis em até 0,12 de PR-AUC, porque fraudes vêm em rajadas no tempo (`cmp_07_estratificado_temporal_holdout.png`).
- **Otimização:** Optuna TPE × Random Search na Random Forest (`opt_random-forest_historico.png`); o que mais importou foi tirar o `class_weight`.
- **Campeão:** Random Forest otimizada, limiar 0,468518. Figuras `a8_01_limiar.png` e `a8_stream_confusion_matrix.png`.
- **Curva de aprendizado:** `a9_curva_aprendizado.png` (depois de rodar `make learning-curve`).

## Página 5 — Demonstração

- Vídeo curto (2–3 min) da demo: `make up`, a DAG verde no Airflow, o MLflow com os experimentos, o dashboard recebendo transações e o slider de limiar mudando a matriz de confusão. Suba o vídeo no YouTube (não listado) ou no Google Drive e incorpore.
- Prints do dashboard (painel de saúde, indicadores ao vivo, distribuição dos scores) e do MLflow (lista de experimentos e o modelo `fraudazero@champion`).

## Página 6 — Limitações e equipe

- Limitações: copie a seção 10 de `resultados.md`.
- Equipe: os mesmos nomes e usuários do GitHub da tabela do README.
