# Auditoria da branch `revisao/geral-entrega` contra a especificação

Data: 02/12/2026. Branch `revisao/geral-entrega` em `edd4741`, idêntica a `origin/revisao/geral-entrega`. Especificação usada: `[CESAR School] - AM - Especificação de Projeto .pdf` (AM 2026.6, unidade 2a).
Escopo: leitura, execução e verificação. **Nenhum arquivo do repositório foi alterado além deste.**

> **Atualização em 03/12/2026 (sessão 3, detalhes em `docs/CONTEXTO.md`, S3.1–S3.9):**
> - resolvidos: o intervalo da inflação (+0,03 a +0,12), a A9 (`resultados.md` §8), as pendências 3 (subscriber com o Postgres fora do ar) e 5 (`a8_campeao.py` pelo alias `champion`), o esqueleto do relatório no template SBC (`reports/relatorio/`, ainda sem texto) e a `AIRFLOW_PORT` (padrão 8080);
> - continuam abertos: o texto do relatório, os @ do GitHub e o Google Sites, o "Projeto 6", os experimentos `comparacao` e `otimizacao` num clone limpo e as métricas ao vivo.

## Resumo

- **O sistema funciona de ponta a ponta a partir de um clone limpo.** Com `make up` e o dataset baixado pelo comando do README, os 8 serviços sobem em 7 min 24 s. A DAG fica verde sozinha em ~21 min, e a API passa a servir o campeão com o limiar 0,468518 sem nenhum ajuste manual. O campeão retreinado do zero reproduziu exatamente os números do MLflow original: PR-AUC 0,7601 no holdout, 0,8009 no 5-fold temporal e 0,8619 no 5-fold estratificado. O `make verify` passou 6 de 6 checagens e o smoke test 2 de 2.
- **O maior risco de nota é a Comunicação (20%).** Não existe relatório no template SBC em `reports/`, nem os fontes do template. Pela especificação, sem isso a nota de Comunicação é 0.
- **No README faltam itens exigidos:** 3 dos 5 `@` do GitHub e o link do Google Sites ainda são `TODO`.
- **Num clone limpo, o MLflow só tem `baseline` e `campeao`.** Os experimentos `comparacao` e `otimizacao` existem só no MLflow da máquina do Irvin, e o notebook 03 falha num clone limpo.
- **A9 (curva de aprendizado) não foi executada.** O comando existe, mas `reports/resultados.md` ainda tem `TODO(número)`.
- **"Projeto 6":** a especificação pede que o dashboard inclua métricas da solução do "Projeto 6". Não há nenhuma menção a isso no repositório. É uma pergunta para o grupo.

---

## Parte 1 — O que mudou nesta branch

`git log --oneline main..HEAD`: **30 commits** sobre `main` (`c9f9d50`, merge do PR #2). `git diff --stat main..HEAD`: 37 arquivos, +11.817 / −262 linhas (8.443 delas são o HTML executado do notebook 04).

| Área | O que foi feito | Commits principais |
|---|---|---|
| **Dados e ML** | `src/train.py` (+346 linhas): `ingest` passa a validar colunas, nulos e rótulos; `prepare` grava de forma atômica; `final` idempotente (hash do `best_params.json` na versão); novos comandos `learning_curve` (A9), `monitor` (métricas ao vivo) e `backfill_artifacts` (curva ROC e importância das variáveis nas runs antigas). `src/validation.py`: `plot_roc_curve`, `feature_importance`. Notebook 01 com a linha "Encoding"; notebook 03 com curvas ROC; **notebook 04 novo** (otimização, campeão, limiar, stream, curva de aprendizado), gerado por `scripts/build_nb04.py`. `reports/resultados.md` (A10). Rótulos do `a8_campeao.py` corrigidos | `528e134`, `f08da53`, `957a199`, `87a4205`, `8970746`, `7ff5a67` |
| **Infra / MLOps** | Compose com healthchecks e `service_healthy`, 2 workers no MLflow e no Airflow, rotação de logs, `FORCE_RETRAIN`; `.dockerignore`; DAG `fraudazero_pipeline` = `ingest → prepare → baseline → final → reload_api` e nova DAG `fraudazero_monitor` (horária); simulador com `tx_id` único por execução; subscriber com repontuação, sessão MQTT persistente e índice em `received_at`; `make verify` (`scripts/verify_e2e.py`), `make test-unit`, `make learning-curve`, `make notebooks`; GitHub Actions (`.github/workflows/ci.yml`); `.gitattributes` (Makefile em LF) | `89a6353`, `2618153`, `10cbe52`, `005eb32`, `ac67082`, `f5a4060`, `d6eaa51`, `e5fdcb2`, `2eb56dd` |
| **API** | Limiar lido da tag `threshold` do campeão (prioridade: `FRAUD_THRESHOLD` → tag → 0,5); recarga automática do `champion` a cada 60 s; inferência com `n_jobs=1`; `/health` com os campos extras `model_version` e `threshold` | `f262ea7`, `d865705` |
| **Dashboard** | Redesign: abas "Operação ao vivo", "Modelo e limiar" e "Infraestrutura"; balanço financeiro; slider de limiar; painel de saúde; métricas do campeão vindas do MLflow; atualização a cada 5 s (`st.fragment(run_every=5)`) | `6aaaa48`, `c3a1804`, `f926b81` |
| **Relatório e docs** | `docs/REVISAO.md` (revisão estática), `docs/DEMO.md` (roteiro da apresentação), `docs/GOOGLE_SITES.md` (roteiro do site), README atualizado (equipe parcial, execução, DAG, problemas comuns). **Nenhum relatório SBC** | `1816651`, `b6520b7`, `660edb8`, `66bc829`, `edd4741` |

Working tree local (não commitado): `notebooks/03_comparacao.ipynb` e `notebooks/04_otimizacao_campeao.ipynb` aparecem como modificados, mas o código das células é idêntico ao HEAD e não há saídas. É diferença só de formatação ou metadados do JSON, que pode ser descartada.

### Estado das tarefas do plano (`PLANO_IMPLEMENTACAO.md`)

Nenhum checkbox do plano foi marcado (todos estão `- [ ]`); o estado abaixo vem das evidências.

| Tarefa | Estado | Evidência |
|---|---|---|
| A1–A8 | ✅ Concluídas | `docs/CONTEXTO.md` (sessões 1 e 2), MLflow, `reports/resultados.md` |
| A9 Diagnóstico | ⚠️ Pela metade | Over/underfitting discutido (notebook 03, seção 8; `resultados.md` §8), mas a curva de aprendizado **não foi rodada**: não há `reports/figs/a9_*`, e o notebook 04 mostra "figura a9_curva_aprendizado.png ainda não gerada" |
| A10 Insumos do relatório | ⚠️ Pela metade | `reports/resultados.md` existe e confere com o MLflow, mas tem `TODO(número)` na A9 e nas métricas ao vivo |
| B1–B10 | ✅ Concluídas | Verificadas no teste da Parte 2 |
| B11 Reprodutibilidade | ⚠️ | Clone limpo testado nesta auditoria, **na mesma máquina** (o plano pede "outra máquina") |
| C0 Template SBC | ❌ Não feita | `reports/` não tem template; só existe `C:\Users\Irvin\Downloads\sbc_template.pdf` (o PDF de instruções, não os fontes) |
| C1 API | ✅ | `api/main.py`; `/predict` testado |
| C2 / C3 Dashboard e monitoramento | ✅ (código e HTTP) | `app/dashboard.py`; HTTP 200 e `/_stcore/health=ok`. **A aparência não foi conferida visualmente nesta auditoria** |
| C4 Relatório SBC | ❌ Não feita | Nenhum PDF em `reports/` |
| C5 README e site | ⚠️ | 3 `@` em `TODO`; link do Google Sites em `TODO` (roteiro pronto em `docs/GOOGLE_SITES.md`) |
| C6 Roteiro da apresentação | ✅ | `docs/DEMO.md` |
| C7 Ensaio e vídeo | ❓ Sem evidência | Nada no repositório indica ensaio ou vídeo de backup |

---

## Parte 2 — Teste do "único comando"

**Procedimento:** `docker compose stop` na stack original (sem `down -v`). `git clone -b revisao/geral-entrega https://github.com/JuliaTBarros/fraudazero.git C:\dev\fraudazero-teste`. Depois, **só os passos do README**:
- passo 2: download do dataset com o comando PowerShell do README;
- passo 3: `make up`.

Nenhum `.env`, override ou passo extra.

| Etapa | Resultado | Horário |
|---|---|---|
| Passo 2: download do dataset (`curl.exe` + `Expand-Archive`) | ✅ 6 s, sem login; `creditcard.csv` com 150.828.752 bytes | — |
| Passo 3: `make up` | ✅ `rc=0`, **444 s (7 min 24 s)**, build das imagens incluído | 09:34:59 → 09:42:23 |
| 8 serviços de pé | ✅ mosquitto, postgres (healthy), mlflow (healthy), airflow, api (healthy), subscriber, simulator, dashboard | 09:42 |
| Airflow em `http://localhost:8080` | ✅ (porta livre nesta execução; ver pendência 8) | 09:43:06 |
| DAG `fraudazero_pipeline` rodou sozinha | ✅ `ingest`, `prepare`, `baseline`, `final`, `reload_api`: todas `success` | 09:43 → **09:56:11** |
| API servindo o baseline | ✅ `model_version=1`, `threshold=0.5` | 09:44:23 (~9 min) |
| API servindo o campeão | ✅ `{"status":"ok","model_loaded":true,"model_version":2,"threshold":0.468518}` | 09:56:11 (**~21 min**) |
| DAG `fraudazero_monitor` | ✅ verde (execução agendada e manual). Não registrou métricas porque, até ali, nenhuma das 1.716 transações pontuadas era fraude ("ainda não há transações pontuadas das duas classes"). Comportamento correto | 09:57 |

**Precisou de algo fora do README?** Não. Observações:
- o README pede `make` ou `docker compose up --build -d`; nesta máquina havia `make` (w64devkit);
- a porta 8080 estava livre porque o contêiner `avaliacao-pratica-release-app-1` tinha sido parado antes; com ele de pé, o Airflow não subiria (o README trata disso em "Problemas comuns");
- não foi preciso `.env` nem credencial.

**Fluxo completo (stack de teste)**

| Checagem | Resultado |
|---|---|
| Simulador → MQTT | ✅ `mosquitto_sub` recebe `{"tx_id": "tx-1796215392-0-1130", ...}` (o `tx_id` inclui a execução) |
| Subscriber → Postgres | ✅ 1.127 linhas às 09:52, **100% com score**. As 123 transações que chegaram antes de existir modelo (API em 503) foram repontuadas sozinhas ("Repontuadas 123 transações sem score") |
| Fluxo contínuo | ✅ `make verify`: 1.573 → 1.603 linhas em 15 s (+30, ~2/s), 100% com score, última há 0 s |
| API → inferências | ✅ `make verify`: fraude real → score 0,9333, `is_fraud=true`; legítima real → 0,0000, `false`; limiar 0,468518. É o mesmo score da sessão 2 (0,93329) |
| MLflow | ✅ `fraudazero@champion` = versão 2, run `random-forest-champion`, tags `threshold=0.468518` e `best_params_sha=e0d7af0ccd97` |
| Dashboard | ✅ HTTP 200 e `/_stcore/health=ok`; lê do Postgres a cada 5 s. **Não aberto no navegador** nesta auditoria |
| `make verify` | ✅ **6 de 6** checagens |
| `pytest tests/test_smoke.py` | ✅ 2 passed |
| RAM em regime | ~2,9 GB no total (Airflow 1,5 GB; MLflow 0,6 GB; demais < 0,25 GB cada), com 8 GB para o Docker |

**Reprodutibilidade dos números** (campeão retreinado do zero × MLflow original, run `04c8c420…`): holdout 0,7601 [0,626; 0,873], temporal 0,8009, estratificado 0,8619, recall 0,7115, precisão 0,9487, F1 0,8132, ROC-AUC 0,9515. **Idênticos.**

**Limiar no `docker compose up` do zero:** ✅ **0,468518**, vindo da tag do modelo, sem configuração manual (`docker-compose.yml:107` deixa `FRAUD_THRESHOLD` vazio; `api/main.py:81` `resolve_threshold`). Antes do `final` terminar, a API usa 0,5 com o baseline (9 a 21 min após o `make up`).

**Lacuna encontrada:** o MLflow do clone limpo só tem os experimentos `baseline` (1 run) e `campeao` (1 run). **`comparacao` e `otimizacao` não são recriados pela DAG**: existem só no MLflow da máquina original, que tem baseline 7, comparacao 9, otimizacao 95, campeao 1 e monitoramento 1. Se o professor rodar do zero, não verá esses experimentos.

**Ao terminar:** a stack de teste foi parada (`docker compose stop`; os contêineres e volumes `fraudazero-teste_*` continuam no Docker) e a original foi religada. Detalhes do religamento em "Ações tomadas durante a auditoria", no fim.

---

## Parte 3 — Checklist da especificação

Legenda: ✅ completo · ⚠️ parcial · ❌ ausente

### Dados e análise (15%)

| Item | Status | Evidência | O que falta |
|---|---|---|---|
| Leitura do bootstrap dataset | ✅ | `src/train.py:47` `ingest` (valida colunas, nulos e rótulos), `:81` `prepare` (80% por `Time`); `notebooks/01_eda.ipynb`, seção 1 | — |
| EDA em notebook com estatísticas descritivas | ✅ | `01_eda.ipynb`, seção 1 ("tipos, nulos, duplicados e estatísticas descritivas"); executado do zero sem erros (22 s) | — |
| Tratamento com justificativa (limpeza, duplicados, normalização, encoding, ausentes) | ✅ | `01_eda.ipynb`, seção 4 (tabela de decisões, incluindo "Encoding de categóricas: não se aplica"); `src/features.py:27` `preprocessor` (dentro do Pipeline); `src/validation.py:66` `load_train` (remove 840 cópias) | — |
| ≥ 5 visualizações com interpretação | ✅ | 7 figuras (`reports/figs/eda_01` … `eda_07`), cada uma com a célula "Interpretação" logo abaixo (11 células de interpretação ou leitura no notebook) | — |
| Notebook com EDA do bootstrap **e** das etapas de preparação | ✅ | `01_eda.ipynb`, seção 4: aplica o `preprocessor()` do pipeline e mostra o resultado; `02_experimentos.ipynb`, seção 6 (protocolo) | — |

### Modelagem e validação (30%)

| Item | Status | Evidência | O que falta |
|---|---|---|---|
| Holdout, k-fold estratificado, LOO (ou inviabilidade), estabilidade, over/underfitting, generalização | ✅ (A9 ⚠️) | `src/validation.py:108` `holdout_temporal`, `:140` `cv_stratified`, `:149` `cv_temporal`, `:157` `bootstrap_ci`; `02_experimentos.ipynb`, seções 2–5 (LOO medido e justificado: 16–23 h projetadas); `03_comparacao.ipynb`, seções 4, 5 e 8; teste único no `stream.csv` (PR-AUC 0,7892) | Rodar a curva de aprendizado (`make learning-curve`) e preencher `resultados.md` §8 |
| Otimização (Grid/Random/Optuna) com estratégia, espaço e resultados | ✅ | `src/train.py:594` `tune` (Optuna TPE e Random Search, objetivo no 5-fold temporal, 30 trials); experimento `otimizacao` (95 runs, original); `opt_*.png`; `04_otimizacao_campeao.ipynb`; `resultados.md` §6 | — |
| Baseline com justificativa e métricas de validação | ✅ | Regressão logística, `class_weight="balanced"` (`src/train.py:231`); run `3f733249…`: holdout 0,7330, 5-fold 0,7200 ± 0,0299 (conferido no MLflow); `02_experimentos.ipynb`, seções 2–3 | — |
| ≥ 3 modelos da lista, com métricas definidas antes | ✅ | Os 5 da lista (KNN, Árvore, RF, AdaBoost, MLP), 9 variantes (`src/train.py:321` `candidate_models`, `:390` `compare`); métricas definidas em `02_experimentos.ipynb`, seção 1 ("Métricas, definidas antes de qualquer comparação") | — |
| Visualizações da comparação e análise crítica | ✅ | `03_comparacao.ipynb` (interpretação após cada gráfico; seção 10, análise crítica); `cmp_01` … `cmp_07` | `cmp_08_curvas_roc.png` é gerada pelo notebook 03, mas **não está commitada** |
| Modelo fora da disciplina com validação do professor | ✅ não se aplica | Nenhum modelo fora da lista (logística é o baseline citado na especificação) | — |
| Notebooks rodam do zero, kernel limpo, sem erros | ⚠️ | Executados nesta auditoria (`nbconvert --execute`, kernel novo): **01 ✅ (22 s), 02 ✅ (20 s), 04 ✅ (14 s)**; **03 ❌ no clone limpo** (`AttributeError: 'NoneType' object has no attribute 'experiment_id'`, porque não existe experimento `comparacao`) e **✅ contra o MLflow original** (221 s) | O 03 depende do histórico do MLflow. Ver item (a)3 da lista final |

### MLOps e integração (25%)

| Item | Status | Evidência | O que falta |
|---|---|---|---|
| MLflow: parâmetros, métricas, artefatos, experimentos separados, modelo salvo e registrado | ⚠️ | Original: `baseline` 7, `comparacao` 9, `otimizacao` 95, `campeao` 1, `monitoramento` 1; modelo `fraudazero` registrado, `champion` = v6 (S2.8 do CONTEXTO). Clone limpo: **só `baseline` e `campeao`** | A especificação exige os três experimentos; num `make up` do zero, dois deles não aparecem |
| Sistema embarcado (simulado) publicando via MQTT | ✅ | `embedded/simulator.py` (`tx_id` na linha 25); `mosquitto_sub` confirmou as mensagens | — |
| Recepção e persistência em banco | ✅ | `subscriber/main.py` (sessão persistente nas linhas 156–160, repontuação na linha 80); Postgres com 100% das linhas pontuadas | Robustez a quedas longas: ver pendência 3 |
| DAG do Airflow: ingestão, preparação e disponibilização | ✅ | `dags/fraud_pipeline.py`: `ingest → prepare → baseline → final → reload_api`; verde do zero em ~13 min de execução | — |
| Modelo integrado ao pipeline, consumindo dados novos e gerando inferências | ✅ | Subscriber pontua cada mensagem via API; repontuação automática; `fraudazero_monitor` (horária) mede o desempenho ao vivo; API recarrega o `champion` sozinha | — |
| Inferências via API | ✅ | `POST /predict` → `{"score","is_fraud","threshold"}` (contrato mantido); `make verify` | — |
| Dashboard interativo (dados da infraestrutura, indicadores, métricas, previsões, monitoramento) | ✅ (código e HTTP) | `app/dashboard.py`: abas de operação, modelo/limiar e infraestrutura; slider de limiar (linha 452); saúde dos serviços (linha 226); atualização a cada 5 s (linha 588) | Conferência visual com o fluxo rodando (não feita aqui) |
| Métricas do "Projeto 6" no dashboard | ❌ / ❓ | A especificação (seção 4, Dashboard): "Não só podem como devem incluir métricas relacionadas à solução apresentada em Projeto 6". **Nenhuma menção no repositório.** O PDF não define o que é o Projeto 6; pelo contexto (6º período), deve ser o projeto integrador do semestre, mas isso não foi encontrado nos arquivos da máquina | O grupo precisa confirmar o que é o Projeto 6 (ou perguntar ao professor) e decidir quais métricas dele cabem no dashboard |
| Docker Compose, um único comando | ✅ | Parte 2: `make up` sobe tudo em 7 min 24 s; DAG verde e campeão servido em ~21 min | — |

### Comunicação (20%)

| Item | Status | Evidência | O que falta |
|---|---|---|---|
| Relatório PDF em `reports/`, template SBC sem alterações | ❌ | `reports/` tem `README.md`, `resultados.md`, `figs/` e `notebooks/`; **nenhum PDF e nenhum fonte do template**. Na máquina só existe `Downloads\sbc_template.pdf` (o PDF do modelo, não os `.tex`/`.sty`/`.bst`) | Obter os fontes do template anexo à especificação e escrever o relatório. **Sem isso, nota 0 em Comunicação** |
| Cobertura (decisões, resultados, limitações, protocolo, vazamento no k-fold, ICs, campeão e limiar, teste no stream) | ❌ (insumos ✅) | Sem relatório. Todos os insumos existem em `reports/resultados.md` (§3 protocolo e estratificado × temporal; §5 ICs; §7 campeão, limiar e stream; §10 limitações) e no CONTEXTO (S2.2–S2.8) | Escrever o relatório a partir desses insumos |
| Números do relatório batem com MLflow e CONTEXTO | ⚠️ (sem relatório) | `resultados.md` × MLflow original: baseline holdout 0,7330 ✅, 5-fold 0,7200 ± 0,0299 ✅; campeão holdout 0,7601 ✅, temporal 0,8009 ✅, estratificado 0,8619 ✅, stream 0,7892 ✅, recall 0,7067 ✅, precisão 0,9636 ✅. **Inconsistência menor:** `resultados.md` §3 diz que o estratificado superestima em "+0,05 a +0,12"; incluindo o AdaBoost com SMOTE (S2.5), o intervalo é **+0,03 a +0,12** (como no "Estado atual" do CONTEXTO) | Corrigir esse intervalo; conferir o relatório quando existir |
| README: nomes, @ GitHub, nome criativo, instruções, descrição, link do Google Sites | ⚠️ | Nome "FraudaZero" ✅; instruções detalhadas ✅ (validadas na Parte 2); descrição ✅; nomes completos ✅; **@ do Jeronimo Rossi, Matheus Martins Veríssimo e Vinícius José Matias Marques em `_TODO: @usuário_`**; **link do Google Sites em `TODO`** | Preencher os 3 @ e criar e linkar o site (`docs/GOOGLE_SITES.md` tem o roteiro) |
| Estrutura de pastas compatível | ✅ | `data/`, `notebooks/`, `src/`, `embedded/`, `dags/`, `api/`, `app/`, `mlruns/`, `reports/`, `Dockerfile`, `docker-compose.yml`, `requirements.txt`, `README.md`, mais `subscriber/`, `docker/`, `tests/`, `scripts/`, `docs/` (ajuste permitido pela especificação) | — |

---

## Parte 4 — Pendências das sessões anteriores

| # | Pendência | Status | Evidência |
|---|---|---|---|
| 1 | Limiar do campeão no compose e no `.env.example`, não só no shell | ✅ Resolvida de outro jeito (melhor) | O limiar vem da **tag `threshold` do modelo** (`api/main.py:81`); `docker-compose.yml:107` e `.env.example` deixam `FRAUD_THRESHOLD` vazio, só para sobrescrever. Teste do zero: API com 0,468518 sem configuração manual |
| 2 | Simulador reinicia em `tx-0-0` e é descartado pelo `ON CONFLICT` | ✅ Resolvida | `embedded/simulator.py:25`, `tx-{run_id}-{lap}-{i}` com `run_id = int(time.time())`; visto no teste (`tx-1796215392-…`) |
| 3 | Consumidor perde mensagens se o Postgres cair | ⚠️ Parcial | Sessão persistente (`client_id` fixo, `clean_session=False`, `subscriber/main.py:156-160`): mensagens publicadas enquanto o subscriber está fora são reentregues. **Restam dois buracos:** (a) o Mosquitto está com `persistence false` (`docker/mosquitto/mosquitto.conf`) e usa o limite padrão de fila (1.000 mensagens): a 2 msg/s, uma queda do Postgres maior que ~8 min descarta mensagens, e um reinício do broker perde a sessão; (b) com o Postgres fora, o `INSERT` no `on_message` (linha 137) lança exceção e derruba o processo, que é reiniciado pelo Docker (`restart: unless-stopped`). Funciona, mas por reinício, não por tratamento |
| 4 | Transações sem score nunca repontuadas | ✅ Resolvida | `subscriber/main.py:80` `rescore_loop` (a cada 30 s, transações de até 1 dia); no teste, "Repontuadas 123 transações sem score" |
| 5 | `scripts/a8_campeao.py` lendo a run "mais recente" | ❌ Não resolvida | Linhas 49–53: ainda busca por nome (`runs.loc[run_name, "run_id"]`, a mais recente com aquele nome). Ele grava `champion_source_run` no `best_params.json`, mas não lê dali. Risco baixo: só muda se o `tune` for rodado de novo |
| 6 | A9 (curva de aprendizado) e A10 (`reports/resultados.md`) | ⚠️ A10 ✅ / A9 ❌ | A10: `reports/resultados.md` completo e conferido, exceto os `TODO(número)`. A9: comando `learning_curve` (`src/train.py:829`, `make learning-curve`) pronto, **mas não executado**; sem `reports/figs/a9_*` |
| 7 | scikit-learn e imbalanced-learn iguais nos dois requirements | ✅ Resolvida | Bloco "pilha do modelo" idêntico: scikit-learn 1.6.1, imbalanced-learn 0.13.0, numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, mlflow 2.22.5. Prova prática: modelo treinado no Airflow carregado na API no teste do zero |
| 8 | Porta 8080 | ✅ Documentada | `docker-compose.yml:87` publica em `127.0.0.1:8080` (a porta do README); funcionou porque a 8080 estava livre. O README, em "Problemas comuns", explica como trocar para 8081 num `compose.override.yml`. Nesta máquina, o contêiner `avaliacao-pratica-release-app-1` (restart `unless-stopped`) volta a ocupar a 8080 se for religado |

---

## O que falta, por prioridade

### (a) Pode custar nota

| # | Item | Bloco | Esforço |
|---|---|---|---|
| 1 | **Relatório no template SBC** (fontes do template anexo + texto + PDF em `reports/`). Sem ele, Comunicação = 0. Os insumos estão prontos em `reports/resultados.md` e no CONTEXTO | Comunicação 20% | **Alto:** 1 a 2 dias de escrita (o conteúdo existe; o trabalho é redação e diagramação no template) |
| 2 | **README:** os 3 `@` do GitHub e o link do Google Sites (o site também precisa ser criado) | Comunicação | @: 5 min. Site: 2 a 4 h seguindo `docs/GOOGLE_SITES.md` |
| 3 | **Experimentos `comparacao` e `otimizacao` só existem no MLflow do Irvin.** Num `make up` do zero o professor não os vê e o notebook 03 falha | MLOps 25% / Modelagem | Opções: (i) **apresentar a partir da máquina do Irvin** e deixar no repositório os notebooks executados em HTML (`make notebooks`) e prints do MLflow (**~30 min**); (ii) um alvo `make experiments` que rode `compare` e um `tune` reduzido (~1–2 h de máquina, ~1 h de código); (iii) exportar o histórico do MLflow para outra máquina (backup do banco + `mlruns/`, ~1 h) |
| 4 | **"Projeto 6"** no dashboard: a especificação diz que os dashboards devem incluir métricas da solução do Projeto 6 | MLOps (dashboard) | Descobrir o que é (perguntar ao professor ou ao grupo): 15 min. Implementar: depende, de 2 h a 1 dia |
| 5 | **A9: rodar a curva de aprendizado** e preencher `resultados.md` §8 (o diagnóstico de over/underfitting é exigido) | Modelagem 30% | ~10 min de máquina (`make learning-curve`) + 30 min de leitura e escrita |
| 6 | Notebooks executados em HTML em `reports/notebooks/` (hoje só o 04) | Análise / Modelagem | ~15 min (`make notebooks` na máquina com o histórico) |
| 7 | Commitar `reports/figs/cmp_08_curvas_roc.png` (o notebook 03 a cita e ela não está no repositório) | Modelagem | 5 min (vem junto com o item 6) |
| 8 | Corrigir em `resultados.md` §3: "+0,05 a +0,12" → "+0,03 a +0,12" | Comunicação | 2 min |

### (b) Risco para a apresentação ao vivo

| # | Item | Esforço |
|---|---|---|
| 1 | **Tempo da primeira subida:** ~7 min de build + ~21 min até o campeão ser servido. Antes disso, a API serve o baseline com limiar 0,5. **Subir a stack antes da aula** (o `docs/DEMO.md` já recomenda) | 0 (planejamento) |
| 2 | **Poucas fraudes na tela:** com 0,5 s por transação, a primeira fraude pode demorar (no teste, 1.716 transações sem nenhuma), e o `monitor` e as métricas ao vivo de precisão e recall ficam vazios até lá. Usar `SIM_INTERVAL_S=0.05` no `.env` (dica já no README) e subir com antecedência | 5 min |
| 3 | **Porta 8080** ocupada por outro projeto nesta máquina (`avaliacao-pratica-release-app-1`, restart `unless-stopped`): se ele voltar, o Airflow não sobe. Antes da demo: `docker stop avaliacao-pratica-release-app-1` ou `docker update --restart=no avaliacao-pratica-release-app-1` | 2 min |
| 4 | **Dashboard não conferido visualmente** nesta auditoria (só HTTP e dados). Abrir com o fluxo rodando e ensaiar as abas | 30 min (ensaio) |
| 5 | **Vídeo de backup** (C7) inexistente | 1 a 2 h |
| 6 | **A stack original desta máquina** está com contêineres antigos (de antes desta branch, Airflow em 8081). Para a demo, recriar com o código da branch: `make up` na pasta original. **Atenção:** a DAG vai rodar o `final`, retreinar e mover o `champion` para uma versão nova (o modelo é o mesmo, determinístico; só muda o número da versão citado nos documentos, hoje "versão 6") | ~25 min de máquina |
| 7 | Queda do Postgres por mais de ~8 min perde mensagens (pendência 3); improvável numa demo curta | — |

### (c) Melhorias (não afetam a nota diretamente)

| # | Item | Esforço |
|---|---|---|
| 1 | `a8_campeao.py` ler o run pelo `champion_source_run` ou por um `run_id` fixo | 15 min |
| 2 | Mosquitto com `persistence true` e volume, `max_queued_messages` maior; `try/except` no `INSERT` do subscriber (sem depender do reinício do contêiner) | 30 min |
| 3 | Marcar os checkboxes do `PLANO_IMPLEMENTACAO.md` (tudo está `- [ ]`) | 10 min |
| 4 | Descartar as diferenças de formatação de `notebooks/03` e `04` no working tree local (`git checkout -- notebooks/03_comparacao.ipynb notebooks/04_otimizacao_campeao.ipynb`) | 1 min |
| 5 | Testar o clone limpo em **outra** máquina (B11) | 1 h |

---

## Ações tomadas durante a auditoria (efeitos colaterais)

- **Stack de teste:** clone em `C:\dev\fraudazero-teste`, projeto Compose `fraudazero-teste`. Parada com `docker compose stop`; contêineres, volume `fraudazero-teste_pgdata` e o dataset baixado continuam no disco. Para limpar: `cd C:\dev\fraudazero-teste && docker compose down -v` e apagar a pasta.
- **Stack original:**
  - **Religamento:** o `docker compose start` falhou com o `docker-compose.yml` desta branch ("container fraudazero-mlflow-1 has no healthcheck configured": os contêineres antigos não têm o healthcheck que o compose novo exige). Os 8 contêineres foram religados com `docker start`, exatamente como estavam (imagens antigas, Airflow em 8081). `champion` continua na **versão 6**.
  - **DAG pausada:** antes de subir o scheduler, **a DAG `fraudazero_pipeline` foi pausada** (`airflow dags pause`). O Airflow original lê `dags/` e `src/` ao vivo da pasta, que está nesta branch. Sem a pausa, a DAG atrasada rodaria o `final` novo e moveria o `champion` da versão 6. Para reativar: `docker exec fraudazero-airflow-1 airflow dags unpause fraudazero_pipeline`.
  - **Monitoramento:** a DAG nova `fraudazero_monitor` não existia no banco do Airflow original, foi criada ativa e rodou uma vez. Isso criou o experimento `monitoramento` (1 run) no MLflow original. Não mexe no registro de modelos.
- Notebooks executados para o teste: as saídas ficaram fora do repositório (pasta temporária da sessão). Figuras geradas na execução foram gravadas no clone, não no repositório original.

---

## Reauditoria (03/12/2026, `main` em `dc26967`)

Depois do merge da `jera/integracao` no `main` (S4.1 do CONTEXTO). Base: o que entrou desde `edd4741`, mais as checagens do CI nesta branch (ruff format: 41 arquivos ok; `docker compose config` ok; pytest: 12 passed e 2 skipped, os de smoke).

### O que entrou no `main` desde `edd4741`

13 commits: 7 de IrvinAmilcar e 6 de Jeronimo Rossi. São 63 arquivos, +19.928 / −135 linhas, a maior parte dos HTMLs dos notebooks.

| Área | O que entrou | Commits |
|---|---|---|
| **Dados e ML** | `a8_campeao.py` pelo alias `champion`; `tune` não regrava o `best_params.json` numa reprodução; comando `notebooks` (`.ipynb` executado com `keep_output` e `.html` em `reports/notebooks/`); figuras em 200 dpi sem cortes; curva PR do stream rotulada `champion` | `5bb6422`, `37da7bd`, `af095b3` |
| **MLOps / infra** | DAG manual `fraudazero_experiments` + `make experiments` (A6, A7, stream, A9 e notebooks; ~4–5 h); persistência do Mosquitto (`persistence true`, volume `mosquitto-data`); subscriber com nova tentativa de conexão ao Postgres; `AIRFLOW_PORT` (padrão 8080) com o `verify_e2e.py` lendo a variável do `.env` | `37da7bd`, `2e7883e`, `e095a0c`, `4a73906` |
| **Dashboard** | Gráficos de fluxo e latência só com o trecho contínuo mais recente; marcas inteiras no eixo de alertas | `9a83f97` |
| **Relatório e resultados** | Esqueleto SBC em `reports/relatorio/` (template oficial, compila, sem texto); `resultados.md`: A9 (§8), intervalo +0,03 a +0,12 (§3) e reprodução num clone limpo (§11); HTML de `01_eda` e `02_experimentos`; `04` atualizado | `d5a52b8`, `dd2f517`, `cd42445`, `af095b3` |
| **Docs e site** | `docs/AUDITORIA.md`, S3 e S3.11 no CONTEXTO; `docs/site_assets/` (prints do MLflow e da API, blocos HTML do Google Sites); `docs/PAUSA.md` removido | `edd9170`, `cd42445`, `3a911af`, `86fdd2a` |

**Versões combinadas, conferidas no `main`:**
- `a8_campeao.py` usa `get_model_version_by_alias`.
- Subscriber com `save()` e nova tentativa para `OperationalError`/`InterfaceError`, mais o teste `test_subscriber_retries_while_postgres_is_down`.
- `AIRFLOW_PORT` tem uma implementação só: `${AIRFLOW_PORT:-8080}` no compose e `AIRFLOW_PORT=8080` no `.env.example`.
- `resultados.md` com as seções 1 a 11, sem duplicadas, com "+0,03 a +0,12" e sem nenhum "+0,05".

### Status de cada item da auditoria

Legenda: ✅ resolvido · ⏳ pendente · 🆕 problema novo

**Parte 3 — checklist da especificação**

| Item | Status | Evidência |
|---|---|---|
| Dados e análise (5 itens) | ✅ (já estavam) | `01_eda.ipynb`; HTML executado agora em `reports/notebooks/01_eda.html` |
| Validação, estabilidade e over/underfitting (A9) | ✅ | `resultados.md` §8; `reports/figs/a9_curva_aprendizado.{png,csv}`; run `curva-aprendizado` (`diagnostico`) |
| Otimização, baseline e ≥ 3 modelos | ✅ (já estavam) | §4–§6; reproduzidos numa stack nova (§11) |
| Visualizações da comparação | ⏳ | `cmp_08_curvas_roc.png` continua sem commit (o notebook 03 a gera) |
| Notebooks rodam do zero | ⏳ parcial | 01, 02 e 04 sem dependência; o 03 roda numa stack nova **depois** do `make experiments` (§11). Faltam o HTML do 03 e os `.ipynb` com saída em `reports/notebooks/` (`make notebooks`) |
| MLflow com os 3 experimentos num clone limpo | ✅ | `make experiments` recria `comparacao` e `otimizacao` (§11: 8 de 9 runs da A6 e a A7 reproduzidas). Custo: ~4–5 h, disparo manual |
| MQTT, banco, DAG, integração, API, compose | ✅ | Teste da Parte 2; persistência do Mosquitto (`docker/mosquitto/mosquitto.conf`) |
| Dashboard | ⏳ | Correção dos gráficos (`9a83f97`); **conferência visual** ainda não feita |
| Métricas do "Projeto 6" | ⏳ | Nada no repositório |
| Relatório SBC | ⏳ parcial | Template oficial e esqueleto que compila (`reports/relatorio/`); **sem texto e sem PDF** |
| Números do relatório × MLflow | ✅ (`resultados.md`) | Intervalo corrigido; A9 escrita. Falta o relatório para conferir |
| README | ⏳ | 3 `_TODO: @usuário_` (Jeronimo, Matheus, Vinícius) e o link do Google Sites (`README.md:12-17, 25`) |
| Estrutura de pastas | ✅ | Sem mudança |

**Parte 4 — pendências**

| # | Pendência | Status | Evidência |
|---|---|---|---|
| 1 | Limiar do campeão sem configuração manual | ✅ | Tag `threshold` (Parte 2) |
| 2 | `tx_id` do simulador | ✅ | `embedded/simulator.py` |
| 3 | Mensagens perdidas com o Postgres fora | ✅ | `save()` com nova tentativa (testado: 363 transações contínuas, 0 reinícios) + Mosquitto persistente. Resíduo: a fila por cliente continua no padrão do Mosquitto (1.000 mensagens), ou seja, ~8 min de banco fora a 2 msg/s |
| 4 | Repontuação | ✅ | `rescore_loop` |
| 5 | `a8_campeao.py` pela run "mais recente" | ✅ | Alias `champion` |
| 6 | A9 e A10 | ✅ | §8 escrita; A10 completo, **exceto** as métricas ao vivo (§9, `TODO`) |
| 7 | Versões iguais nos `requirements` | ✅ | Sem mudança |
| 8 | Porta 8080 | ✅ | `AIRFLOW_PORT` |

**Problemas novos**

| # | Problema | Evidência | Gravidade |
|---|---|---|---|
| N1 | A §11 atribui a diferença do `mlp-smote` (holdout 0,7168 × 0,7069) a "aleatoriedade não fixada", mas o SMOTE e o MLP usam `random_state=42` (`src/train.py:311, 372`). A causa mais provável é o ambiente: a run original foi no `.venv` do Windows, e a reprodução, no contêiner Linux, com outra build de BLAS e outra aritmética de ponto flutuante. Ajustar a frase antes de ela ir para o relatório | `reports/resultados.md` §11 | Baixa |
| N2 | `notebooks/03_comparacao.ipynb` e `04_otimizacao_campeao.ipynb` foram commitados sem passar pelo `nbstripout` (só formatação do JSON, sem saídas). Em clones com o filtro ativo, aparecem sempre como modificados e bloquearam um merge nesta sessão. Commitar a versão normalizada resolve | `git status` com e sem o filtro | Baixa |
| N3 | A stack original desta máquina está com contêineres antigos e a DAG `fraudazero_pipeline` pausada (auditoria). Para o `make notebooks` e para a demo, é preciso recriar com `make up` (sem `-v`). Quando a DAG for reativada, o `final` vai retreinar (a v6 não tem a tag `best_params_sha`) e o `champion` passa para uma versão nova, com o mesmo modelo | `docker ps -a`; S3.9 | Média (bloqueia o `make notebooks`) |
| N4 | O "Estado atual" do CONTEXTO ainda dizia "nada foi commitado" e "branch `irvin/correcoes-auditoria`" | `docs/CONTEXTO.md` | Corrigido nesta sessão |
