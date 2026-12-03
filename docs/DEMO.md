# Roteiro da apresentação final

Objetivo da demo: mostrar a arquitetura **funcionando de ponta a ponta**, na ordem do dado (sistema embarcado → MQTT → Postgres → Airflow → MLflow → API → dashboard), e defender as decisões técnicas. Tempo sugerido: **10 a 12 minutos** de demo + perguntas.

## 1. Antes da apresentação (30 min antes)

```bash
# 1. Fluxo mais rápido para aparecerem fraudes na tela (~1 a cada 40 s em vez de ~6 min)
echo "SIM_INTERVAL_S=0.05" >> .env          # PowerShell: Add-Content .env "SIM_INTERVAL_S=0.05"

# 2. Subir tudo (se já estiver de pé com o modelo treinado, basta o `make up` para aplicar o .env)
make up                                      # ou: docker compose up --build -d

# 3. Conferir a stack inteira: precisa terminar com "6 de 6 checagens passaram"
make verify                                  # ou: python scripts/verify_e2e.py
```

- Deixe a stack rodando **pelo menos 10 minutos** antes de começar: o dashboard precisa de transações e de algumas fraudes na janela.
- Na primeira subida do zero, a DAG leva ~15 min para treinar o campeão. **Não faça `make reset` no dia.**
- Abra as abas no navegador, nesta ordem: Airflow, MLflow, API (Swagger) e dashboard.
- Tenha à mão o vídeo de backup da demo (ver plano B).

| Aba | Endereço | Login |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5001 | |
| API (Swagger) | http://localhost:8000/docs | |
| Dashboard | http://localhost:8501 | |

## 2. Roteiro da demo, aba por aba

### Terminal (1 min)
- Mostre o `make verify` passando: é a prova de que todos os serviços estão de pé e conversando.
- Fala: "A solução inteira sobe com um comando, `make up`, que é um `docker compose up` com 8 serviços: broker MQTT, Postgres, MLflow, Airflow, API, subscriber, simulador e dashboard."

### Airflow (2 min)
1. Mostre as duas DAGs: `fraudazero_pipeline` (diária) e `fraudazero_monitor` (de hora em hora).
2. Abra o **Graph** da `fraudazero_pipeline`: `ingest → prepare → baseline → final → reload_api`, tudo verde.
3. Abra o log da tarefa `final`: mostre que ela pula o retreino quando `best_params.json` não mudou (idempotência).
- Fala: "O `ingest` valida o contrato da base, o `prepare` separa os 80% iniciais por tempo para treino e os 20% finais viram o fluxo do simulador, o `final` treina o campeão com os hiperparâmetros otimizados e o `reload_api` avisa a API."

### MLflow (2 a 3 min)
1. Lista de experimentos: `baseline`, `comparacao`, `otimizacao`, `campeao`, `diagnostico` e `monitoramento`.
2. Em `comparacao`, selecione as runs e use **Compare** pela métrica `pr_auc`.
3. Abra a run `random-forest-champion` → aba **Artifacts**: matriz de confusão, curva PR, curva ROC, importância das variáveis e o modelo salvo.
4. **Models** → `fraudazero` → alias `champion` e a tag `threshold = 0.468518`.
- Fala: "Cada run registra parâmetros, métricas, artefatos e o modelo. A API não tem o modelo fixo no código: ela carrega `models:/fraudazero@champion` e usa o limiar gravado na versão."

### API, Swagger (1 min)
1. `GET /health`: `model_loaded: true`, versão e limiar.
2. `POST /predict` → **Try it out**. O corpo abaixo só mostra o formato do contrato (30 features); para mostrar uma fraude de verdade, troque pelos valores da primeira linha com `Class = 1` do `data/stream/stream.csv` (na verificação da A8, a 1ª fraude do stream recebeu score 0,9333 e `is_fraud: true`).

```json
{"features": {"Time": 0, "V1": 0, "V2": 0, "V3": 0, "V4": 0, "V5": 0, "V6": 0, "V7": 0, "V8": 0, "V9": 0, "V10": 0, "V11": 0, "V12": 0, "V13": 0, "V14": 0, "V15": 0, "V16": 0, "V17": 0, "V18": 0, "V19": 0, "V20": 0, "V21": 0, "V22": 0, "V23": 0, "V24": 0, "V25": 0, "V26": 0, "V27": 0, "V28": 0, "Amount": 10}}
```

Dica: o `make verify` já pontua a 1ª fraude e a 1ª legítima do stream e imprime os scores; use-os como referência na fala.

### Dashboard (3 a 4 min): o fechamento
1. **Cabeçalho:** as pílulas de status (API com a versão do modelo, MLflow, Postgres e há quantos segundos chegou a última transação).
2. **Boletim:** a frase-resumo com fraudes barradas, fraudes que passaram e clientes legítimos bloqueados, em valor.
3. **Operação ao vivo:** balanço financeiro, fluxo por minuto, distribuição dos scores com o limiar e a tabela das últimas transações suspeitas.
4. **Modelo e limiar:** arraste o slider de 0,47 para ~0,05. Mostre que o recall sobe, mas os falsos alarmes disparam (é o "cotovelo" da curva PR). Volte para 0,47. Mostre à direita as métricas do campeão vindas do MLflow, incluindo o teste final no stream.
5. **Infraestrutura:** serviços, latência da inferência (mediana e p95) e transações sem score.

## 3. Decisões técnicas para defender

| Decisão | Por quê (uma frase) |
|---|---|
| **PR-AUC** como métrica principal, não acurácia | Com 0,17% de fraudes, "nunca é fraude" acerta 99,8%; a PR-AUC mede o que importa e a ROC-AUC fica otimista com tantas legítimas |
| **Split temporal** (80% iniciais treino, 20% finais stream) | O sistema aprende com o passado e pontua o futuro; `Time` do stream nunca aparece no treino |
| **Três conjuntos**: desenvolvimento (CV e otimização), holdout temporal (escolha do modelo e do limiar), stream (teste único) | Cada decisão usa dados que a próxima etapa não viu; o stream é a estimativa sem viés de seleção |
| **5-fold temporal além do estratificado** | O estratificado embaralha o tempo e superestima os modelos flexíveis em até 0,12 de PR-AUC (fraudes vêm em rajadas) |
| **Leave-One-Out descartado** | Seriam 227 mil treinos (16 a 23 h só para a logística) e não existe PR-AUC com uma linha por validação |
| **Desbalanceamento só dentro do Pipeline** (`class_weight`, SMOTE, undersampling) | Reamostrar ou escalar antes do split vaza informação da validação |
| **Hora do dia em seno/cosseno** | `Time` bruto não se repete no futuro; a hora se repete e concentra fraude de madrugada |
| **Optuna TPE × Random Search** | Mesmo espaço, splits e orçamento: o TPE chega ao mesmo topo com mais consistência |
| **Random Forest otimizada como campeã** | Melhor no holdout (0,760) e no temporal (0,801); no stream, PR-AUC 0,789, recall 71% e precisão 96% |
| **Limiar 0,468518 (máximo F1 no holdout)** | Equilibra fraudes perdidas e falsos alarmes; fica gravado no modelo, não no código |
| **Modelo servido pelo alias `champion`** | Trocar de modelo é mover o alias; a API recarrega sozinha |
| **Subscriber resiliente** | Repontua transações sem score e mantém a sessão MQTT entre reinícios |

## 4. Limitações (diga antes que perguntem)

- **Holdout pequeno:** 52 fraudes; o IC 95% da PR-AUC tem ~±0,13 de largura, então a vantagem da RF sobre a logística e o MLP não é estatisticamente significativa.
- **Teto de recall:** 10 a 14 das 52 fraudes do holdout recebem score abaixo de 0,1 em todos os modelos; parecem legítimas para as variáveis disponíveis.
- **Base anonimizada (PCA) e curta (~48 h):** pouca interpretação das variáveis e nenhuma sazonalidade além do ciclo diário.
- **Rótulo em tempo real é artificial:** o simulador publica o rótulo histórico só para medir; num banco real ele chegaria dias depois (chargeback).
- **Sem retreino com dados novos:** de propósito, porque o stream é o conjunto de teste. Num sistema real, os rótulos confirmados alimentariam a DAG.
- **Infraestrutura de demonstração:** sem autenticação (portas só em 127.0.0.1), Airflow com LocalExecutor e tudo numa máquina.

## 5. Plano B (se algo oscilar na hora)

| Sintoma | Ação rápida (≤ 1 min) |
|---|---|
| Dashboard parado ("Fluxo MQTT" amarelo ou vermelho) | `docker compose restart simulator subscriber` |
| API "aguardando modelo" ou fora do ar | `docker compose restart api`; se continuar, `curl -X POST localhost:8000/reload` |
| Transações sem score | Esperar 30 s: o subscriber repontua sozinho quando a API volta |
| MLflow fora do ar | `docker compose restart mlflow` (a API continua servindo o modelo já carregado) |
| Airflow lento ou fora | Não é crítico para a demo ao vivo: mostre o print da DAG verde e siga |
| Página do dashboard em branco | Recarregar a aba; se persistir, `docker compose restart dashboard` |
| Pouca fraude na tela | Janela "20 mil" ou "50 mil" no seletor do dashboard |
| Algo grave, sem tempo | Passar para o **vídeo de backup** (gravado com a stack funcionando) e os prints em `docs/site_assets/` |

Comandos de diagnóstico: `make verify` (o que está falhando), `make logs` (todos os serviços) e `docker compose ps` (quem está de pé).
