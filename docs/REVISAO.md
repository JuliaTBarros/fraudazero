# Revisão geral para a entrega (30/11/2026)

Branch `revisao/geral-entrega`. Conferência de cada item da especificação (CESAR School, AM 2026.6, unidade 2a) contra o repositório, com o que foi corrigido nesta branch e o que ainda falta.

> **Limite desta revisão:** foi uma revisão estática do código, sem Docker e sem o dataset na máquina usada. As mudanças foram verificadas com testes unitários (`tests/test_unit.py`, 7 passando), um teste da API com MLflow simulado e um teste do `monitor` com banco SQLite. **Antes de dar merge, rodem `make reset && make up` do zero e acompanhem a DAG até o fim** (ver "Como validar", no fim).

## 1. Requisitos x situação

Legenda: ✅ atende · 🟡 atende com ressalva · ❌ falta

| Bloco (peso) | Requisito | Situação | Evidência / observação |
|---|---|---|---|
| Análise de Dados (15%) | Leitura do bootstrap dataset, EDA em notebook, estatísticas descritivas | ✅ | `notebooks/01_eda.ipynb`, `prepare` (80% por `Time`) |
| | Tratamento justificado (limpeza, normalização, encoding, ausentes) | ✅ | `src/features.py` (dentro do Pipeline), dedupe em `validation.load_train`, justificativas no notebook 01 |
| | Mínimo de 5 visualizações interpretadas | ✅ | 7 figuras `reports/figs/eda_*` |
| | Notebook visível para o professor | 🟡 | `make notebooks` gera os HTML executados em `reports/notebooks/`; falta rodar e commitar os HTML |
| Modelagem e Validação (30%) | Holdout, k-fold estratificado, LOO justificado, estabilidade, over/underfitting | ✅ | `src/validation.py`; LOO discutido no notebook 02 |
| | Otimização (Grid/Random/Optuna) documentada | ✅ | `tune`: Optuna TPE × Random Search, `reports/figs/opt_*`, `src/best_params.json` |
| | Baseline + ≥ 3 modelos (KNN, Árvore, RF, AdaBoost, MLP) com visualizações e análise crítica | ✅ | `compare` (9 variantes), notebook 03, `reports/figs/cmp_*` |
| | Curva de aprendizado (A9) | 🟡 | Comando `learning_curve` (`make learning-curve`) pronto e testado com dados sintéticos; falta rodar com o dataset e escrever a leitura em `reports/resultados.md` |
| | `reports/resultados.md` com números e runs de origem (A10) | ✅ | Números das execuções registradas em `docs/CONTEXTO.md`, com experimento/run de cada um; só a tabela da A9 e as métricas ao vivo estão como `TODO(número)` |
| MLOps (25%) | MLflow: parâmetros, métricas, artefatos, experimentos separados, modelo salvo | ✅ | experimentos `baseline`, `comparacao`, `otimizacao`, `campeao` e, agora, `monitoramento` |
| | Sistema embarcado simulado + MQTT + persistência | ✅ | `embedded/`, Mosquitto, `subscriber/` → Postgres |
| | Airflow: ingestão, preparação, disponibilização para treino | ✅ (corrigido) | A DAG agora inclui `final` e `monitor` (antes só treinava o baseline) |
| | Modelo **validado** integrado ao pipeline + inferência via API | ✅ (corrigido) | Antes um `make up` do zero servia a regressão logística com limiar 0,5. Agora serve a RF campeã com o limiar da A8 |
| | Dashboard: dados da aquisição, indicadores, métricas, previsões, monitoramento | ✅ (melhorado) | Ver seção 2 |
| | Docker Compose com tudo em um comando | 🟡 | `make up`/`docker compose up --build -d`. Falta a prova de "clone limpo em outra máquina" (B11) |
| Comunicação (20%) | Relatório **no template SBC** | ❌ **crítico** | `reports/` só tem as figuras. O template não está no repositório (C0). Sem ele, nota 0 em Comunicação |
| | README: nomes + usuários do GitHub, nome da solução, instruções, descrição, link do Google Sites | 🟡 | Jeronimo incluído; @IrvinAmilcar e @JuliaTBarros preenchidos. Faltam os usuários de Jeronimo, Matheus e Vinícius e o link do site (roteiro em `docs/GOOGLE_SITES.md`) |
| Apresentação | Demo integrada + decisões + limitações | 🟡 | Ensaiar com o `make up` do zero e gravar vídeo de backup (C7) |

## 2. O que mudou nesta branch (um commit por tema)

1. **Build mais leve (`.dockerignore`).** O contexto de build enviava o dataset (~150 MB), o `mlruns/` e o `.git` a cada `docker compose up --build`.
2. **Simulador: `tx_id` único por execução.** Ao reiniciar, o simulador voltava a publicar `tx-0-0` e o subscriber descartava tudo por horas (`ON CONFLICT DO NOTHING`), deixando o dashboard parado na demo. Agora o id é `tx-<execução>-<volta>-<linha>`. O código foi para funções (`make_payload`, `main`) para poder ser testado. *Contrato MQTT:* só muda o formato do texto do `tx_id`, que continua string única.
3. **API usa o limiar do modelo campeão.** O `final` já gravava o limiar (0,468518) como tag da versão, mas a API ignorava e usava `FRAUD_THRESHOLD=0.5` do compose. Agora a ordem é: `FRAUD_THRESHOLD` (se definido no `.env`) → tag `threshold` → 0,5. Isso resolve a pendência "fixar 0.468518 no compose" sem duplicar o número, e o limiar acompanha o modelo se o campeão mudar. A API também tenta carregar o modelo já na subida e o `/health` ganhou os campos extras `model_version` e `threshold` (os campos do contrato continuam iguais).
4. **DAG reproduz o campeão e monitora (B5/B6).** Nova tarefa `final` depois do `baseline`, com `execution_timeout` de 1 h, e `retries=1` em todas. Para a DAG diária não retreinar a RF todo dia (~12 min), `final` grava o hash de `best_params.json` na versão do modelo e só retreina quando o arquivo muda. Nova tarefa `monitor` (comando `python -m src.train monitor`): lê as transações que chegaram pelo MQTT e foram pontuadas, e registra PR-AUC, recall, precisão, F1, taxa de falhas e latência no experimento `monitoramento`. Isso cobre o "consumo automático de novos dados" com dados reais do pipeline, sem contaminar o treino com o stream, que é o conjunto de teste.
5. **Índice em `received_at` (B4).** O dashboard e o `monitor` leem sempre as transações mais recentes.
6. **Dashboard (C2/C3).** Painel de saúde (API e versão do modelo, MLflow, Postgres, idade da última transação, taxa de falhas de pontuação); indicadores ao vivo (vazão, alertas, fraudes reais, precisão, recall, PR-AUC, latência p95); histograma dos scores por classe; matriz de confusão; **slider de limiar** para simular o trade-off precisão × recall sem mexer na API; transações e alertas por minuto; seção "Modelo em produção" com as métricas do campeão lidas do MLflow; janela de análise configurável. Troca de `use_container_width` (descontinuado no Streamlit) por `width="stretch"`.
7. **Testes unitários** (`tests/test_unit.py` e `make test-unit`): contrato de features, hora cíclica, pré-processador, `choose_threshold`, métricas, corte temporal e `tx_id` do simulador. Rodam no contêiner; no `.venv` só com ruff/pytest eles são pulados.
8. **Documentação:** README (DAG nova, tempo da primeira execução, limiar, porta 8080, `make test-unit`, TODOs de entrega destacados), `notebooks/README.md` (notebook 03 e exportação para HTML) e este arquivo.

## 2b. Varredura de melhorias (segunda rodada)

| Área | Problema encontrado | Melhoria |
|---|---|---|
| API | A RF foi treinada com `n_jobs=-1`; pontuando uma transação por vez, cada predição abria um pool de threads | `n_jobs=1` na inferência (mesmo resultado). Medido numa RF equivalente com 400 árvores, em máquina de 2 núcleos: **92 → 24 ms por transação**. Com mais núcleos, o ganho é maior |
| API | Se o `reload_api` falhasse, a API ficava servindo o modelo antigo até reiniciar; sem modelo, cada transação batia no MLflow | Confere o alias `champion` a cada `MODEL_REFRESH_S` (60 s) e recarrega se a versão mudou; sem modelo, tenta no máximo a cada 10 s; carregamento protegido por lock |
| DAG | `reload_api` tinha `\|\| echo`: a tarefa ficava verde mesmo com a API fora | `curl` com 6 tentativas e falha visível |
| DAG | Execução diária retreinava o baseline e regravava os CSVs todo dia (versões repetidas no registro) | `prepare`, `baseline` e `final` pulam o que já está feito; `FORCE_RETRAIN=1` refaz |
| DAG | `monitor` só rodava uma vez por dia | DAG própria, `fraudazero_monitor`, de hora em hora |
| Dados | `ingest` só contava linhas | Valida colunas do contrato, nulos e rótulos (falha cedo com mensagem clara) |
| Dados | Corrida na 1ª subida: o simulador podia ler o `stream.csv` ainda sendo gravado | Gravação atômica (arquivo temporário + `os.replace`) |
| Subscriber | Transação gravada sem score (API fora ou sem modelo) ficava sem previsão para sempre | Thread que repontua as linhas sem score a cada 30 s |
| Subscriber | Mensagem fora do contrato derrubava o processo; reinício perdia as mensagens publicadas no meio-tempo | Mensagem inválida é descartada com log; sessão MQTT persistente (`client_id` fixo, `clean_session=False`), e o broker guarda as mensagens QoS 1 |
| Subscriber | Uma conexão HTTP nova por transação | `requests.Session` (conexão reaproveitada) |
| Compose | `depends_on: service_started` não garantia MLflow/API de pé; sem limite de logs | Healthchecks no MLflow e na API, `service_healthy` nas dependências; rotação de logs (3 × 10 MB por serviço) |
| Compose | RAM: MLflow e Airflow com 4 workers gunicorn cada | 2 workers em cada (o `CLAUDE.md` aponta a RAM como a principal armadilha) |
| Dashboard | Um pool de conexões novo a cada interação | `st.cache_resource` |
| Qualidade | Nada rodava sozinho | GitHub Actions (`.github/workflows/ci.yml`): `ruff format --check`, `docker compose config` e testes em cada push/PR; 11 testes unitários (antes 7) |
| Script A8 | Saída do terminal com rótulos trocados (registrado na S2.8) | Rótulos corrigidos ("limiar publicado", "limiar exato") |
| Demo | ~1 fraude a cada 6 min no ritmo padrão | Dica no README: `SIM_INTERVAL_S=0.05` para a apresentação |

**De propósito, não mudou:** a ordenação do `prepare` (trocar o algoritmo de ordenação poderia mudar a ordem de transações com o mesmo `Time` e deixar de reproduzir os números do relatório), os contratos (MQTT, `/predict`, tabela) e as versões fixadas do stack.

## 2c. Auditoria final dos critérios técnicos

**Análise de Dados (15%)**
- `01_eda.ipynb`: 7 visualizações (mínimo exigido: 5), cada uma seguida de uma célula "Fig. N — Interpretação". Estatísticas descritivas, ausentes (0) e duplicados (840) checados no notebook.
- Tabela de tratamento com justificativa para ausentes, duplicados, escala de `Amount`, outliers, `Time`, `V1`–`V28` e desbalanceamento. **Acrescentada a linha "Encoding de categóricas"**, que faltava: não se aplica (tudo numérico), e a única codificação é a cíclica da hora.

**Modelagem e Validação (30%)**
- `02_experimentos.ipynb`: holdout temporal, k-fold estratificado com estabilidade (desvio, CV por fold), Leave-One-Out justificado com medição de custo (16–23 h projetadas), protocolo de três conjuntos.
- `03_comparacao.ipynb`: baseline + **KNN, Árvore, Random Forest, AdaBoost e MLP** (os 5 da lista), com PR-AUC por fold, estratificado × temporal × holdout, ICs pareados, matrizes de confusão, curvas PR, treino × validação e custo. **Acrescentadas as curvas ROC** (seção 6, `cmp_08_curvas_roc.png`), com leitura de por que a ROC só serve de referência.
- **Novo `04_otimizacao_campeao.ipynb`** (gerado por `scripts/build_nb04.py`): estratégia e espaço de busca da otimização, TPE × Random Search, importância dos hiperparâmetros, campeão, limiar, teste final no stream e curva de aprendizado. Roda sem dataset e sem MLflow; o HTML executado já está em `reports/notebooks/`.
- **Modelos fora da lista da disciplina: nenhum.** A regressão logística é o baseline, que a especificação cita como exemplo. SMOTE e undersampling são técnicas de balanceamento, não modelos. Se o grupo quiser incluir outro modelo (ex.: XGBoost), **validar com o professor antes**, como pede a especificação.

**MLOps (25%)**
- Toda run do protocolo padrão (`evaluate_and_log`) agora registra também **curva ROC** e **importância das variáveis** (`feature_importance.png/.csv`; árvores, RF, AdaBoost e logística). As runs `*-tuned` recebem as figuras da otimização (`tuning/`).
- `make mlflow-artifacts` (`python -m src.train backfill_artifacts`) completa as runs **já existentes** com esses artefatos, sem retreinar: a curva ROC sai do `holdout_scores.csv` e a importância, do modelo salvo.
- Experimentos separados: `baseline`, `comparacao`, `otimizacao`, `campeao`, `diagnostico` (curva de aprendizado) e `monitoramento` (métricas ao vivo).
- **`make verify`** (`scripts/verify_e2e.py`, só biblioteca padrão): checklist PASS/FAIL de API /health, inferência real com uma fraude e uma legítima do stream, transações chegando no Postgres via MQTT, `fraudazero@champion` no MLflow, Airflow e dashboard.

**Dashboard e apresentação**
- Redesign completo (`app/dashboard.py`, `app/style.css`, `.streamlit/config.toml`): cabeçalho com status dos serviços, frase-resumo com o balanço financeiro (fraudes bloqueadas, fraudes que passaram e clientes legítimos barrados, em valor), abas "Operação ao vivo", "Modelo e limiar" e "Infraestrutura", simulador de limiar com quadro de decisões e estados de aquecimento. A paleta dos gráficos foi validada para daltonismo.
- `docs/DEMO.md`: ordem das abas, comandos, decisões para defender, limitações e plano B.

## 3. O que ainda falta, por prioridade

| # | Pendência | Por que importa | Como fazer |
|---|---|---|---|
| 1 | **Relatório no template SBC** (C0 + C4) | 20% da nota; fora do template = 0 | Copiar o template do professor para `reports/` e escrever com a skill `relatorio-sbc`, tirando os números de `reports/resultados.md` |
| 2 | **`make reset && make up` do zero** e DAG completa (incluindo `final`); `make test` e `make test-unit` | Valida esta branch e a reprodutibilidade (Docker) | Seção 4 abaixo |
| 3 | **Rodar a curva de aprendizado (A9)** | Diagnóstico de over/underfitting pedido na especificação | `make learning-curve`; commitar `reports/figs/a9_curva_aprendizado.{png,csv}` e preencher a seção 8 de `reports/resultados.md` |
| 4 | **Gerar os notebooks em HTML** | O professor vê a EDA e os experimentos sem rodar nada | `make notebooks` e commitar `reports/notebooks/*.html` (o 04 já está lá). O 03 só na máquina com o histórico do MLflow |
| 5 | **Usuários do GitHub** de Jeronimo, Matheus e Vinícius | Exigido na seção 6 da especificação | Trocar os `_TODO: @usuário_` da tabela do README |
| 6 | **Google Sites** | Link exigido no README | Criar seguindo `docs/GOOGLE_SITES.md` e colar o link no README |
| 7 | Ensaiar a demo e gravar vídeo de backup (C6/C7) | Apresentação final | O vídeo também vai para o site |
| 8 | Testar o clone limpo em outra máquina (B11) | "Execução completa por meio de um único comando" | `make up` + `make verify` |
| 9 | **Completar os artefatos das runs antigas no MLflow** | Curva ROC e importância das variáveis em todas as runs | `make mlflow-artifacts` (uma vez, na máquina com o histórico) |

**Limitações para citar no relatório:** o rótulo do stream só existe por ser uma base histórica (num sistema real chegaria com atraso, por chargeback); a DAG não retreina com dados novos de propósito (o stream é o teste final); a base é anonimizada por PCA, o que limita a interpretação das features; os serviços não têm autenticação (portas só em 127.0.0.1); o Airflow com `LocalExecutor` num contêiner só serve para a demo.

## 4. Como validar esta branch

```bash
make reset && make up          # do zero, com data/raw/creditcard.csv presente
# Airflow (http://localhost:8080): a DAG fraudazero_pipeline deve ficar toda verde (~15 min na 1ª vez)
curl http://localhost:8000/health   # model_loaded=true, model_version = a versão do campeão, threshold=0.468518
make test                       # smoke test (API)
make test-unit                  # testes unitários no contêiner
make learning-curve             # A9: gera reports/figs/a9_curva_aprendizado.*
make notebooks                  # gera reports/notebooks/*.html
docker compose restart simulator   # o dashboard deve continuar recebendo transações (tx_id novo)
```

No dashboard (http://localhost:8501): os cards de saúde ficam "ok", o slider de limiar muda a matriz de confusão e a seção "Modelo em produção" mostra a run `random-forest-champion`. Rodem a tarefa `monitor` no Airflow depois de alguns minutos de fluxo e confiram o experimento `monitoramento` no MLflow.
