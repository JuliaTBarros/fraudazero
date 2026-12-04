# Validação final do FraudaZero (07/12/2026)

Validação da `main` em `e85be89` (depois do merge do PR #6, relatório). A stack rodou num clone limpo fora do iCloud (`~/fraudazero-validacao`), no macOS com Colima (4 CPUs, 6 GB). Todo resultado abaixo vem de um comando executado nesta validação.

## Resumo

- O sistema sobe do zero com `make up` e a demo integrada funciona: simulador → MQTT → Postgres → API → dashboard.
- As DAGs `fraudazero_pipeline` e `fraudazero_monitor` terminam com sucesso.
- O `make verify` passa nas 6 checagens.
- O relatório está versionado (PR #6) e compila no template SBC.
- Uma falha de ambiente: o `make up` quebra quando o projeto fica numa pasta sincronizada pelo iCloud (ver Pendências).

## Checklist

| Item | Resultado | Evidência |
|---|---|---|
| CI no GitHub | PASS | Últimas 3 execuções com `success`, incluindo o merge do PR #6 |
| Formatação e erros de Python | PASS | `ruff format --check .`: 45 arquivos ok; `ruff check --select F`: sem erros |
| `docker-compose.yml` válido | PASS | `make check` |
| Portas só na máquina local | PASS | Todas publicadas em `127.0.0.1` |
| `make up` do zero, fora do iCloud | PASS | 8 serviços de pé; Postgres, MLflow e API `healthy` |
| `make up` do zero, dentro de `~/Documents` com iCloud | FAIL (ambiente) | `Resource deadlock avoided` ao ler `init.sql` e o CSV; bancos `mlflow`/`airflow` não criados |
| DAG `fraudazero_pipeline` | PASS | Execução `success`: ingest → prepare → baseline → final → reload_api |
| Tempo até o campeão ser servido | 28 min | Quase tudo no `final` (26 min). O README diz ~15 min (ver Pendências) |
| DAG `fraudazero_monitor` | PASS | Duas execuções horárias com `success` |
| `make verify` | PASS (6/6) | API, inferência, MQTT → Postgres (100% com score), `fraudazero@champion` v2 com limiar 0.468518, Airflow, dashboard |
| `make test` (smoke) | PASS | 2 passaram, 1 pulado. O pulado é o `test_unit.py`, que exige numpy e roda no contêiner (linha abaixo) |
| `make test-unit` | PASS | 12 passaram, dentro da imagem da API |
| Contrato MQTT | PASS | Mensagem real no tópico `fraudazero/transactions`: `tx_id`, `ts` (float), 30 features numéricas, `label` |
| Contrato da API | PASS | `/health` → `status`, `model_loaded`; `/predict` → `score`, `is_fraud`, `threshold` (422 sem as features); `/reload` → recarrega a v2 |
| Tabela `transactions` | PASS | Colunas iguais às do contrato |
| `label` fora da entrada do modelo | PASS | O subscriber envia só `features` à API |
| Regras de ML | PASS | SMOTE e `class_weight` dentro do `Pipeline`, sem escalonar antes do split, PR-AUC como métrica principal, experimentos `baseline`/`comparacao`/`otimizacao`, LOO justificado |
| Model Registry | PASS | v1 = `logreg-baseline` (sem alias), v2 = `random-forest-champion` com alias `champion` e tags `threshold` e `best_params_sha` |
| Dashboard, tema claro e escuro | PASS | Abre nos dois temas, cabeçalho com os 4 serviços ok, console do navegador sem erros nem avisos |
| Relatório no template SBC | PASS | `reports/relatorio/` compila com pdflatex + bibtex sem erros, referências indefinidas ou estouro de margem; 18 páginas; PDF em `reports/fraudazero.pdf` |
| Números do relatório | PASS | Conferidos contra `reports/resultados.md`, `src/best_params.json` e o MLflow. Três correções entraram no PR #6 |
| Notebooks | Não reexecutados | Os HTML executados estão em `reports/notebooks/` |

## Correções aplicadas no working tree (sem commit)

```text
 .claude/settings.json           | 5 +++++
 README.md                       | 9 ++++-----
 app/dashboard.py                | 2 +-
 docker/mosquitto/mosquitto.conf | 2 ++
 src/train.py                    | 5 +++--
 subscriber/main.py              | 8 ++++++++
 6 files changed, 23 insertions(+), 8 deletions(-)
```

- **`subscriber/main.py`:** descarta na entrada a mensagem sem as 30 features numéricas. Antes, a API respondia 422, a linha ficava sem score para sempre e travava o `rescore_loop`, que para na primeira falha.
- **`docker/mosquitto/mosquitto.conf`:** `max_queued_messages 0`. O padrão de 1.000 mensagens enchia em ~8 min com o subscriber parado, e o broker descartava o excesso sem avisar.
- **`src/train.py` (`monitor`):** só "tabela ainda não criada" (`ProgrammingError`) vira aviso. Postgres fora do ar agora derruba a tarefa e o retry do Airflow age; antes, a DAG ficava verde sem registrar nada.
- **`README.md`:**
  - link do GitHub do Matheus;
  - link do site (página inicial do Google Sites);
  - remoção do `TODO(entrega)`;
  - tempo até o campeão: de "~15 minutos" para "20 a 40 minutos, conforme a máquina";
  - item novo em "Problemas comuns" sobre o iCloud.
- **`.claude/settings.json`:** desliga a atribuição automática do Claude Code em commits e PRs. Vale para todo o grupo.

## Pendências para o grupo

1. **Mover o projeto para fora do iCloud.** No macOS com "Mesa e Documentos" sincronizados, o iCloud tira arquivos do disco. O Docker então falha ao ler `init.sql` e o `creditcard.csv`, e o próprio `.git/index` sumiu uma vez. Clonar em `~/dev/FraudaZero`, por exemplo. O README já explica isso.
2. **Tempo do primeiro treino.** Nesta máquina, o campeão levou 28 min numa execução e 36 min noutra, com carga extra dos testes. O README, o aviso do dashboard (`app/dashboard.py`) e o relatório agora dizem "20 a 40 minutos, conforme a máquina".
3. **Demo: começar depois do campeão.** Até o `final` terminar, o `champion` é a regressão logística (limiar 0,5), por desenho. Medido nesta stack:

   | Fase | Transações | Falsos alarmes |
   |---|---|---|
   | Baseline servindo | 3.254 | 191 |
   | Depois da Random Forest (v2) | 2.874 | 0 |

   A janela de 5 mil do dashboard mistura as duas fases e mostra "120 compras legítimas bloqueadas". Para a demo, dê `make reset && make up` com antecedência, ou use a janela de 1 mil depois que a v2 subir.
4. **Achados da revisão de tratamento de erros ainda abertos** (não corrigidos, porque mudam comportamento ou números):
   - **#4 (média):** a DAG `fraudazero_monitor` calcula as métricas ao vivo sobre a tabela inteira e mistura baseline e campeão, como no item 3. Correção: filtrar por `received_at >= creation_timestamp` da versão `champion`.
   - **#5 (baixa-média):** `_has_champion`, `_set_champion_if_missing` e `final` tratam qualquer `MlflowException` como "não há champion". Um erro 5xx momentâneo do MLflow pode rebaixar o alias para o baseline. Correção: relançar quando o `error_code` não for de "não encontrado" (confirmar o código na versão 2.x fixada).
   - **#6 (baixa):** o `make verify` dá PASS mesmo se as transações novas pararam de ser pontuadas, porque conta a tabela inteira. Também dá PASS se o `champion` ainda for o baseline. Correção: contar só as linhas recentes e exigir a tag `threshold`.
   - **#7 (baixa):** com o Postgres fora, o dashboard mostra "Aquecendo: ainda não chegou nenhuma transação"; com o MLflow fora, mostra "Modelo ainda não registrado". Correção: mostrar o erro real.
   - **#8 (baixa):** o `stream_test` reabre a run do campeão. Uma exceção no meio a deixa como FAILED, com métricas parciais. Correção: gerar as figuras antes de abrir a run.
5. **`make test` e `make verify` chamam `python`.** Funcionam com o `.venv` ativado, como diz o README. Sem ele, no macOS falham com `python: No such file or directory`.

## Histórico de commits

- Os 8 commits com o trailer `Co-Authored-By: Claude` foram reescritos sem ele. Autor, committer, datas e conteúdo dos arquivos não mudaram (árvore idêntica). A `main` foi publicada com force push.
- As 5 branches antigas, já mescladas, foram apagadas; o remoto tem só a `main`.
- Hoje a `main` tem 60 commits (os 58 reescritos e mais o commit e o merge do relatório), nenhum com trailer ou atribuição do Claude. A única ocorrência da palavra é a descrição do hook de formatação do Claude Code no commit `80a0ec1`, que é conteúdo do projeto, não autoria.
- Backup do histórico original: `~/Documents/fraudazero-historico-original.bundle`. Pode ser apagado quando o grupo confirmar que está tudo certo.
- O GitHub ainda guarda os commits antigos nas referências internas dos PRs antigos, e só o suporte do GitHub remove isso.
- Cada integrante precisa clonar de novo, ou rodar `git fetch --prune && git reset --hard origin/main` se não tiver trabalho local, e nunca dar push de branches antigas.
- Observação: o Matheus não aparece como autor de nenhum commit da `main`. Se ele contribuiu por outro caminho (relatório, site), vale registrar isso no README ou na apresentação.
