# Roteiro da apresentação final

**Objetivo:** mostrar a arquitetura funcionando de ponta a ponta, **na ordem em que o dado passa por ela**, e defender as decisões técnicas.
**Tempo:** 10 a 12 min de demo, mais as perguntas.
**Ordem:** simulador → MQTT → banco → Airflow → MLflow → API → dashboard.

Os tempos e comandos abaixo foram medidos em 03/12/2026 (CONTEXTO, S4.3).

## 1. Antes da apresentação

**Quando subir:**

| Situação | Suba com | Por quê |
|---|---|---|
| Stack já usada antes, com o modelo treinado (caso normal) | **30 min antes** | `make up` leva ~1 min (imagens em cache); a API serve o campeão na hora. Os 30 min são para o fluxo encher o dashboard e para conferir tudo com calma |
| Clone limpo / `make reset` (evite no dia) | **45 min antes** | ~7 min de build, mais ~13 min de DAG até o campeão; antes disso, a API serve o baseline com limiar 0,5 |

**Passo a passo:**

```bash
# 1. Fluxo rápido: 20 transações/s, ~1 fraude a cada 40 s (no padrão de 0,5 s, ~1 a cada 6 min).
#    PowerShell: Add-Content .env "SIM_INTERVAL_S=0.05"
echo "SIM_INTERVAL_S=0.05" >> .env

# 2. Subir tudo (o mesmo comando aplica o .env se a stack já estiver de pé)
make up                      # ou: docker compose up --build -d

# 3. Conferir: precisa terminar com "6 de 6 checagens passaram"
make verify                  # ou: python scripts/verify_e2e.py
```

- **Não faça `make reset` nem `docker compose down -v` no dia:** eles apagam o banco e o histórico do MLflow, incluindo os experimentos de comparação e de otimização.
- **Porta 8080 ocupada?** Coloque `AIRFLOW_PORT=8081` no `.env` e rode `make up` de novo; o Airflow fica em `:8081`.
- **Fluxo:** a 20 transações por segundo, o stream inteiro (56.962 transações, 75 fraudes) passa em ~48 min e depois recomeça. Com 30 min de antecedência, o dashboard já tem dezenas de fraudes.
- **Abas no navegador, nesta ordem:**

| Aba | Endereço | Login |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5001 | |
| API (Swagger) | http://localhost:8000/docs | |
| Dashboard | http://localhost:8501 | |

- **Dois terminais** abertos na pasta do projeto: um para o MQTT, outro para o banco.
- Tenha à mão o **vídeo de backup** e os prints em `docs/site_assets/` (plano B, seção 5).

## 2. Roteiro, na ordem do dado

### 1) Sistema embarcado simulado (1 min)

```bash
docker compose logs --tail 3 simulator
```
Mostre a linha `Publicando 56962 transações a cada 0.05s (execução …)`.

> **Fala:** "No lugar de um dispositivo físico, um simulador reproduz o fluxo de um terminal de pagamento. Ele publica, em ordem de tempo, os 20% finais da base, que o modelo nunca viu no treino. Cada mensagem leva as 30 variáveis da transação e o rótulo histórico, que serve só para medir o modelo e nunca entra nele."

### 2) MQTT (1 min)

```bash
docker compose exec mosquitto mosquitto_sub -t fraudazero/transactions -C 3
```
Mostre as mensagens chegando: `{"tx_id": "tx-…", "ts": …, "features": {"Time": …, "V1": …}, "label": 0}`.

> **Fala:** "O transporte é MQTT, num broker Mosquitto, no tópico `fraudazero/transactions`, com QoS 1: a entrega é garantida pelo menos uma vez. O broker tem persistência, então as mensagens em trânsito sobrevivem a um reinício."

### 3) Banco: recepção, inferência e persistência (1 min)

```bash
docker compose exec postgres psql -U fraudazero -d fraudazero -c "SELECT tx_id, round(score::numeric,4) AS score, is_fraud, label, round(latency_ms::numeric,1) AS latencia_ms FROM transactions ORDER BY received_at DESC LIMIT 5;"
```

> **Fala:** "Um consumidor assina o tópico, chama a API para cada transação e grava o resultado no Postgres: score, decisão e latência, ~20 ms. Ele é idempotente (não duplica mensagens). Se a API cair, grava sem score e repontua depois. Se o banco cair, espera e tenta de novo, sem perder mensagens. Testamos isso derrubando o Postgres com o fluxo rodando: nenhuma transação se perdeu."

### 4) Airflow: ingestão, preparação e treino (1 a 2 min)

1. Mostre as três DAGs:
   - `fraudazero_pipeline` (diária);
   - `fraudazero_monitor` (de hora em hora);
   - `fraudazero_experiments` (manual: refaz os experimentos do relatório).
2. Abra o **Graph** da `fraudazero_pipeline`: `ingest → prepare → baseline → final → reload_api`, tudo verde.
3. Abra o log da tarefa `final` e mostre a linha "já reflete best_params.json; nada a fazer" ou "alias 'champion' -> versão …".

> **Fala:** "O `ingest` valida o contrato da base. O `prepare` separa os 80% iniciais, por tempo, para treino. O `final` treina o campeão com os hiperparâmetros otimizados, registra no MLflow e move o alias `champion`; o `reload_api` avisa a API. A DAG é idempotente: só retreina se a configuração do campeão mudar."

### 5) MLflow: experimentos e modelo (2 min)

1. Experimentos `baseline`, `comparacao`, `otimizacao`, `campeao`, `diagnostico` e `monitoramento`.
2. Em `comparacao`: selecione as runs → **Compare** → métrica `pr_auc`.
3. Run `random-forest-champion` → **Artifacts**: matriz de confusão, curva PR, curva ROC, importância das variáveis e o modelo salvo.
4. **Models** → `fraudazero` → alias `champion` e tag `threshold = 0.468518`.

> **Fala:** "Cada run registra parâmetros, métricas, artefatos e o modelo. A API não tem modelo fixo no código: carrega `models:/fraudazero@champion` e usa o limiar gravado na versão. Para trocar de modelo, basta mover o alias."

### 6) API (1 min)

1. `GET /health` no Swagger: `model_loaded: true`, a versão e `threshold: 0.468518`.
2. Os scores de referência estão no `make verify` (passo 1): **1ª fraude do stream → score 0,9333, `is_fraud: true`**; 1ª legítima → ~0,0000.
3. Se quiser rodar o `POST /predict` ao vivo, use uma linha de `data/stream/stream.csv` com as 30 features.

> **Fala:** "A inferência sai por uma API FastAPI com três rotas: `/health`, `/predict` e `/reload`. A resposta traz o score, a decisão e o limiar aplicado."

### 7) Dashboard: o fechamento (3 a 4 min)

1. **Cabeçalho:** pílulas de status (API com a versão do modelo, MLflow, Postgres, "Fluxo MQTT última há 0 s").
2. **Frase-resumo:** fraudes barradas, fraudes que passaram e clientes legítimos bloqueados, em valor. Se houver poucas fraudes na tela, mude a **janela para 20 mil ou 50 mil**: a 20 transações por segundo, a janela de 5 mil cobre só ~4 min.
3. **Operação ao vivo:** fluxo por minuto (~1.200 transações por minuto), distribuição dos scores com o limiar e a tabela das últimas transações suspeitas.
4. **Modelo e limiar:**
   - Arraste o slider de 0,47 para ~0,07. Mostre que o recall sobe, mas os falsos alarmes aparecem: é o "cotovelo" da curva PR. Depois volte para 0,47.
   - À direita, "Modelo em produção" mostra as métricas do campeão no MLflow (holdout 0,760, temporal 0,801, recall 71%, precisão 95%) e as métricas ao vivo.
   - O **teste final no stream** não aparece nesse quadro, porque ele roda uma única vez e não a cada retreino. **Cite-o de memória:** PR-AUC 0,789, recall 71% (53 de 75 fraudes), precisão 96%, 2 falsos alarmes em 56.962 transações (`reports/resultados.md` §7).
5. **Infraestrutura:** serviços, limiar em uso, transações sem score e latência da inferência (mediana ~18 ms, p95 ~21 ms).

> **Fala:** "O dashboard lê o banco a cada 5 segundos. Ele mostra a operação ao vivo, o efeito do limiar e a saúde da solução em tempo de execução."

## 3. Decisões técnicas para defender

| Decisão | Por quê (uma frase) |
|---|---|
| **PR-AUC** como métrica principal, não acurácia | Com 0,17% de fraudes, responder "nunca é fraude" acerta 99,8%. A PR-AUC mede o que importa, e a ROC-AUC fica otimista com tantas legítimas |
| **Split temporal** (80% iniciais treino, 20% finais stream) | O sistema aprende com o passado e pontua o futuro; o `Time` do stream nunca aparece no treino |
| **Três conjuntos**: desenvolvimento (CV e otimização), holdout temporal (modelo e limiar), stream (teste único) | Cada decisão usa dados que a etapa seguinte não viu; o stream é a estimativa sem viés de seleção |
| **5-fold temporal além do estratificado** | O estratificado embaralha o tempo e superestima os modelos flexíveis em 0,03 a 0,12 de PR-AUC, porque fraudes vêm em rajadas |
| **Leave-One-Out descartado** | Seriam 227 mil treinos (16 a 23 h só para a logística), e não existe PR-AUC com uma linha por validação |
| **Desbalanceamento só dentro do Pipeline** (`class_weight`, SMOTE, undersampling) | Reamostrar ou escalar antes do split vaza informação da validação |
| **Hora do dia em seno e cosseno** | O `Time` bruto não se repete no futuro; a hora se repete e concentra fraudes de madrugada |
| **Optuna TPE × Random Search** | Mesmo espaço, mesmos splits e mesmo orçamento: o TPE chega ao mesmo topo com mais consistência |
| **Random Forest otimizada como campeã** | Melhor no holdout (0,760) e no temporal (0,801); no stream, PR-AUC 0,789, recall 71% e precisão 96% |
| **Limiar 0,468518 (máximo F1 no holdout)** | Equilibra fraudes perdidas e falsos alarmes; fica gravado no modelo, não no código |
| **Modelo servido pelo alias `champion`** | Trocar de modelo é mover o alias; a API recarrega sozinha |
| **Ao vivo = offline** | Na demo com o stream completo, a API reproduziu o teste offline transação por transação (CONTEXTO S4.3, item 5) |

## 4. Limitações (diga antes que perguntem)

- **Holdout pequeno:** 52 fraudes. O IC 95% da PR-AUC tem ~±0,13 de largura, então a vantagem da RF sobre a logística e o MLP não é estatisticamente significativa.
- **Teto de recall:** 10 a 14 das 52 fraudes do holdout recebem score abaixo de 0,1 em todos os modelos; para as variáveis disponíveis, elas parecem legítimas.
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
| Airflow lento ou fora | Não é crítico ao vivo: mostre o print da DAG verde e siga |
| Página do dashboard em branco | Recarregar a aba; se persistir, `docker compose restart dashboard` |
| Poucas fraudes na tela | Janela "20 mil" ou "50 mil" no seletor do dashboard |
| Porta 8080 ocupada | `AIRFLOW_PORT=8081` no `.env` e `make up` |
| Algo grave, sem tempo | Passar para o **vídeo de backup** (gravado com a stack funcionando) e os prints em `docs/site_assets/` |

Comandos de diagnóstico: `make verify` (o que está falhando), `make logs` (todos os serviços) e `docker compose ps` (quem está de pé).
