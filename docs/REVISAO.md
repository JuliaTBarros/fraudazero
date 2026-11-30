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
| | Notebook visível para o professor | 🟡 | `nbstripout` remove as saídas: no GitHub o notebook aparece **sem gráficos**. Exportar para HTML (ver `notebooks/README.md`) |
| Modelagem e Validação (30%) | Holdout, k-fold estratificado, LOO justificado, estabilidade, over/underfitting | ✅ | `src/validation.py`; LOO discutido no notebook 02 |
| | Otimização (Grid/Random/Optuna) documentada | ✅ | `tune`: Optuna TPE × Random Search, `reports/figs/opt_*`, `src/best_params.json` |
| | Baseline + ≥ 3 modelos (KNN, Árvore, RF, AdaBoost, MLP) com visualizações e análise crítica | ✅ | `compare` (9 variantes), notebook 03, `reports/figs/cmp_*` |
| | Curva de aprendizado (A9) | ❌ | Pendente na frente A (`docs/CONTEXTO.md`, passagem de bastão) |
| | `reports/resultados.md` com números e runs de origem (A10) | ❌ | Pendente; é o insumo do relatório |
| MLOps (25%) | MLflow: parâmetros, métricas, artefatos, experimentos separados, modelo salvo | ✅ | experimentos `baseline`, `comparacao`, `otimizacao`, `campeao` e, agora, `monitoramento` |
| | Sistema embarcado simulado + MQTT + persistência | ✅ | `embedded/`, Mosquitto, `subscriber/` → Postgres |
| | Airflow: ingestão, preparação, disponibilização para treino | ✅ (corrigido) | A DAG agora inclui `final` e `monitor` (antes só treinava o baseline) |
| | Modelo **validado** integrado ao pipeline + inferência via API | ✅ (corrigido) | Antes um `make up` do zero servia a regressão logística com limiar 0,5. Agora serve a RF campeã com o limiar da A8 |
| | Dashboard: dados da aquisição, indicadores, métricas, previsões, monitoramento | ✅ (melhorado) | Ver seção 2 |
| | Docker Compose com tudo em um comando | 🟡 | `make up`/`docker compose up --build -d`. Falta a prova de "clone limpo em outra máquina" (B11) |
| Comunicação (20%) | Relatório **no template SBC** | ❌ **crítico** | `reports/` só tem as figuras. O template não está no repositório (C0). Sem ele, nota 0 em Comunicação |
| | README: nomes + usuários do GitHub, nome da solução, instruções, descrição, link do Google Sites | 🟡 | Faltam 3 usuários do GitHub (`@usuario`) e o link do Google Sites |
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

## 3. O que ainda falta, por prioridade

| # | Pendência | Por que importa | Quem |
|---|---|---|---|
| 1 | **Relatório no template SBC** (C0 + C4): copiar o template do professor para `reports/`, compilar e escrever com a skill `relatorio-sbc` | 20% da nota; fora do template = 0 | C |
| 2 | **`make reset && make up` do zero** e DAG completa (incluindo `final`); rodar `make test` e `make test-unit` | Valida esta branch e o critério de reprodutibilidade (Docker) | B |
| 3 | `reports/resultados.md` (A10) e curva de aprendizado (A9) | Números do relatório com o run de origem; diagnóstico de overfitting | A |
| 4 | README: usuários do GitHub dos 3 integrantes e link do Google Sites | Exigido explicitamente na seção 6 da especificação | todos |
| 5 | Exportar os notebooks executados para HTML em `reports/notebooks/` | O professor vê a EDA sem precisar rodar nada | A |
| 6 | Ensaiar a demo e gravar vídeo de backup (C6/C7) | Apresentação final | todos |
| 7 | Testar o clone limpo em outra máquina (B11) | "Execução completa por meio de um único comando" | B |

**Limitações para citar no relatório:** o rótulo do stream só existe por ser uma base histórica (num sistema real chegaria com atraso, por chargeback); a DAG não retreina com dados novos de propósito (o stream é o teste final); a base é anonimizada por PCA, o que limita a interpretação das features; os serviços não têm autenticação (portas só em 127.0.0.1); o Airflow com `LocalExecutor` num contêiner só serve para a demo.

## 4. Como validar esta branch

```bash
make reset && make up          # do zero, com data/raw/creditcard.csv presente
# Airflow (http://localhost:8080): a DAG fraudazero_pipeline deve ficar toda verde (~15 min na 1ª vez)
curl http://localhost:8000/health   # model_loaded=true, model_version = a versão do campeão, threshold=0.468518
make test                       # smoke test (API)
make test-unit                  # testes unitários no contêiner
docker compose restart simulator   # o dashboard deve continuar recebendo transações (tx_id novo)
```

No dashboard (http://localhost:8501): os cards de saúde ficam "ok", o slider de limiar muda a matriz de confusão e a seção "Modelo em produção" mostra a run `random-forest-champion`. Rodem a tarefa `monitor` no Airflow depois de alguns minutos de fluxo e confiram o experimento `monitoramento` no MLflow.
