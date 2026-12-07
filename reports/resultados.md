# Resultados finais do FraudaZero (insumo do relatório SBC)

Números finais da frente de Dados e ML (A1–A9), cada um com a origem. **Nenhum valor aqui foi recalculado ou arredondado de cabeça:** todos foram copiados dos registros das execuções em `docs/CONTEXTO.md` (sessões 1 e 2, 23–24/11/2026), que por sua vez saíram do MLflow e dos notebooks executados. Ao citar no relatório, use a coluna "Origem" (experimento e run do MLflow ou figura).

- MLflow: `http://localhost:5001`. Os ids de run abaixo são os da máquina onde os experimentos rodaram; em outra máquina, ou depois de `make reset`, os ids mudam, mas as métricas não (todos os treinos usam `random_state=42`).
- Figuras: `reports/figs/` (PNG, 150 dpi).
- Convenção das métricas no MLflow: sem prefixo = holdout temporal; `train_*` = treino; `cv_valid_*` = 5-fold estratificado; `cv_temporal_*` = 5-fold temporal; `stream_*` = teste final.

## 1. Dados (A1)

| Arquivo | Linhas | Fraudes | % fraude | `Time` (s) | Nulos | Cópias exatas (fraudes) |
|---|---|---|---|---|---|---|
| `data/raw/creditcard.csv` | 284.807 | 492 | 0,1727% | 0 – 172.792 | 0 | 1.081 (19) |
| `data/processed/train.csv` (bootstrap) | 227.845 | 417 | 0,1830% | 0 – 145.247 | 0 | 840 (18) |
| `data/stream/stream.csv` (fluxo MQTT) | 56.962 | 75 | 0,1317% | 145.248 – 172.792 | 0 | 241 (1) |

Origem: `python -m src.train prepare`; CONTEXTO, Etapa 1.

## 2. EDA (A2) e tratamento (A3)

Estatísticas do `train.csv`: 31 colunas numéricas, 0 nulos. `Amount`: média 90,82, mediana 23,40, máximo 19.656,53, assimetria 14,07 (0,14 depois de `log1p`). Fraudes: mediana 12,31, máximo 2.125,87. Desvio-padrão das `V`: de 0,33 a 1,94. Origem: `notebooks/01_eda.ipynb`.

| Figura | Arquivo | Mensagem principal |
|---|---|---|
| 1 | `eda_01_classes.png` | 417 fraudes (0,18%) contra 227.428 legítimas: acurácia é inútil, a métrica é PR-AUC |
| 2 | `eda_02_amount.png` | 37,6% das fraudes têm valor até 1,50 (105 de exatamente 1,00: "teste de cartão") |
| 3 | `eda_03_tempo.png` | Ciclo de 2 dias; a taxa de fraude dispara nos vales de volume (2,05% na hora 26) |
| 4 | `eda_04_hora_do_dia.png` | 1,71% de fraudes às 2h e 1,04% às 4h, contra 0,18% de média |
| 5 | `eda_05_correlacao.png` | V17 (−0,364), V14 (−0,313), V12 (−0,269), V10 (−0,240); `Amount` e `Time` ~0 |
| 6 | `eda_06_top_v.png` | Fraudes na cauda negativa das top 4 `V`, parte sobreposta às legítimas |
| 7 | `eda_07_pca.png` | Maioria das fraudes longe do núcleo legítimo; parte dentro dele (limite do recall) |

Tratamento (tudo dentro do `Pipeline`, exceto a remoção de cópias): sem ausentes; 840 cópias exatas removidas do treino (227.005 linhas, 399 fraudes); `Amount` com `log1p` + padronização, sem remover outliers; `Time` convertido em hora do dia (seno e cosseno); `V1`–`V28` padronizadas; desbalanceamento com `class_weight` ou SMOTE/undersampling só nos folds de treino. Origem: `src/features.py`, CONTEXTO Etapa 5.

## 3. Protocolo de validação (A4)

| Conjunto | Linhas (fraudes) | `Time` (s) | Papel |
|---|---|---|---|
| Desenvolvimento (80% iniciais do treino) | 181.604 (347) | 0 – 125.328 | 5-fold estratificado, 5-fold temporal e toda a otimização |
| Holdout temporal (20% finais do treino) | 45.401 (52) | 125.329 – 145.247 | Comparar modelos, escolher campeão e limiar |
| `stream.csv` | 56.962 (75) | 145.248 – 172.792 | Teste final, uma única vez, só no campeão |

- **Leave-One-Out não se aplica:** seriam 227.005 treinos (projeção de 16 a 23 h só para a regressão logística); não há métrica por fold (uma linha por validação); a variância é alta; e ignora o tempo. Demonstração numa subamostra de 1.000 linhas (50 fraudes): PR-AUC agregada 0,8752, não comparável por causa da prevalência de 5%. Origem: `notebooks/02_experimentos.ipynb`, seção 5.
- **Estratificado × temporal:** o 5-fold estratificado superestima os modelos flexíveis em +0,03 a +0,12 de PR-AUC (de +0,03 no AdaBoost com SMOTE, 0,801 → 0,771, a +0,12 no MLP com SMOTE, 0,850 → 0,731) (fraudes em rajadas caem dos dois lados do corte). Por isso a otimização usa o 5-fold temporal e a escolha usa o holdout. Origem: CONTEXTO S2.4; `cmp_07_estratificado_temporal_holdout.png`.

## 4. Baseline (A5)

Regressão logística, `class_weight="balanced"`. Experimento `baseline`, run `3f7332491d774f18b8ca78fd2a63014f` (protocolo final).

| Estimativa | PR-AUC | Observação |
|---|---|---|
| Holdout temporal | **0,7330** [IC 95% 0,601; 0,839] | recall 0,9038, precisão 0,0221, F1 0,0432 no limiar 0,5 |
| 5-fold estratificado (desenvolvimento) | 0,7200 ± 0,0299 | treino 0,7214 ± 0,0080 |
| 5-fold temporal (desenvolvimento) | 0,7160 ± 0,1426 | |
| ROC-AUC (holdout) | 0,9742 | só referência |

Matriz no holdout (limiar 0,5): TN 43.273 · FP 2.076 · FN 5 · TP 47. Leitura: sem overfitting (treino ≈ validação), com indício de underfitting (não passa de ~0,73 nem no treino). Figuras: `val_01_baseline_pr_holdout.png`, `val_02_baseline_confusao_holdout.png`, `val_03_baseline_estabilidade_folds.png`.

## 5. Comparação de modelos (A6)

Experimento `comparacao`, uma run por modelo (nome da run na 1ª coluna). Holdout no limiar 0,5.

| Run | Estratificado 5-fold | Temporal 5-fold | Holdout [IC 95%] | Recall | Precisão | F1 | Treino (s) |
|---|---|---|---|---|---|---|---|
| **random-forest** | 0,8541 ± 0,0122 | **0,7741 ± 0,1225** | **0,7589** [0,619; 0,870] | 0,6731 | 0,9459 | 0,7865 | 15,0 |
| logreg (baseline) | 0,7200 ± 0,0299 | 0,7160 ± 0,1426 | 0,7330 [0,601; 0,839] | 0,9038 | 0,0221 | 0,0432 | 0,3 |
| mlp | 0,8431 ± 0,0191 | 0,7546 ± 0,1141 | 0,7194 [0,577; 0,833] | 0,7308 | 0,6032 | 0,6609 | 11,8 |
| knn-under | 0,7556 ± 0,0558 | 0,7091 ± 0,1149 | 0,7161 [0,575; 0,836] | 0,7308 | 0,6667 | 0,6972 | 0,2 |
| mlp-smote | 0,8496 ± 0,0118 | 0,7313 ± 0,0723 | 0,7069 [0,565; 0,821] | 0,7308 | 0,5846 | 0,6496 | 15,0 |
| adaboost-smote | 0,8014 ± 0,0188 | 0,7714 ± 0,0971 | 0,6962 [0,572; 0,808] | 0,7885 | 0,2971 | 0,4316 | 198,6 |
| decision-tree | 0,7549 ± 0,0268 | 0,6592 ± 0,1033 | 0,6915 [0,549; 0,825] | 0,7885 | 0,0940 | 0,1680 | 5,3 |
| knn-under-smote | 0,7323 ± 0,0466 | 0,6450 ± 0,1405 | 0,6047 [0,449; 0,746] | 0,8077 | 0,2320 | 0,3605 | 1,0 |
| adaboost-balanced | 0,2757 ± 0,0648 | 0,3903 ± 0,1997 | 0,0960 [0,061; 0,135] | 0,8846 | 0,0178 | 0,0349 | 3,4 |

Diferenças pareadas no holdout (bootstrap, IC 95%): RF − logreg +0,027 [−0,028; +0,085]; RF − mlp +0,040 [−0,022; +0,105]; RF − decision-tree +0,066 [+0,007; +0,131]; RF − knn-under-smote +0,153 [+0,061; +0,245]. Com 52 fraudes no holdout, a vantagem da RF sobre logística, MLP e KNN **não é significativa**. O `adaboost-balanced` degenera (para com 3 estimadores): `class_weight` no estimador base conflita com a reponderação do AdaBoost.

Origem: CONTEXTO S2.4–S2.5; `notebooks/03_comparacao.ipynb`; figuras `cmp_01_pr_auc.png` a `cmp_07_estratificado_temporal_holdout.png`.

## 6. Otimização de hiperparâmetros (A7)

Experimento `otimizacao`. Objetivo: PR-AUC média do 5-fold temporal no desenvolvimento. 30 trials por estratégia; o trial 0 é a configuração padrão da A6.

| Modelo | Estratégia | Temporal: padrão → melhor | Holdout: padrão → otimizado | Duração |
|---|---|---|---|---|
| **Random Forest** | **Optuna TPE** | 0,7741 → **0,8009** (trial 22) | 0,7589 → **0,7601** | 56 min |
| Random Forest | Random Search | 0,7741 → 0,7991 (trial 22) | não avaliada (a melhor é a do TPE) | 32 min |
| MLP (SMOTE) | Optuna TPE | 0,7313 → 0,7587 (trial 22) | 0,7069 → 0,7219 | 49 min |

- Melhor RF (run `random-forest-tuned`, `16177e0b55194868bd4fedac2694754f`): 400 árvores, `max_depth=24`, `min_samples_leaf=2`, `max_features=0.3`, `class_weight=None`. Estratificado 0,8619 ± 0,0077; ROC-AUC 0,9515 (era 0,9273).
- Importância (fANOVA): na RF, `class_weight` responde por 0,97 (sem peso de classe é melhor); no MLP, `learning_rate_init` responde por 0,67.
- TPE × Random Search: valor final parecido (0,8009 × 0,7991), mas nos trials 10–29 a média do TPE foi 0,794 contra 0,781, com 14 trials ≥ 0,795 contra 4.
- Ganho no holdout pequeno e dentro do ruído (+0,001 na RF); a otimização melhorou a calibração (ROC-AUC), não o ranking no topo.

Origem: CONTEXTO S2.6; `src/best_params.json`; figuras `opt_random-forest_historico.png`, `opt_random-forest_importancia.png`, `opt_mlp-smote_historico.png`, `opt_mlp-smote_importancia.png`.

## 7. Campeão, limiar e teste final (A8)

**Campeão: Random Forest otimizada.** Critério: maior PR-AUC no holdout (0,7601 [0,626; 0,873]) e no temporal (0,8009 ± 0,1048), com as três estimativas apontando o mesmo modelo. Treino final em todo o `train.csv` (227.005 linhas): experimento `campeao`, run `random-forest-champion`, modelo `fraudazero` com o alias `champion` (o número da versão muda a cada stack recriada do zero; cite sempre o alias).

**Limiar: 0,468518**, o que maximiza o F1 da classe fraude no holdout (scores do modelo treinado só no desenvolvimento). Gravado como tag `threshold` da versão do modelo; a API o usa por padrão.

| Holdout (45.401 linhas, 52 fraudes) | Limiar | TN | FP | FN | TP | Recall | Precisão | F1 |
|---|---|---|---|---|---|---|---|---|
| Produção (F1 máximo) | 0,468518 | 45.347 | 2 | 15 | 37 | 0,7115 | 0,9487 | 0,8132 |
| Alternativa: recall ≥ 0,80 | 0,038875 | 45.254 | 95 | 10 | 42 | 0,8077 | 0,3066 | 0,4444 |
| Referência | 0,5 | 45.347 | 2 | 16 | 36 | 0,6923 | 0,9474 | 0,8000 |

**Teste final no `stream.csv`** (executado uma única vez; métricas `stream_*` na run do campeão):

| Métrica (56.962 transações, 75 fraudes) | Valor |
|---|---|
| **PR-AUC** | **0,7892** [IC 95% 0,696; 0,872] |
| ROC-AUC | 0,9737 |
| Recall | 0,7067 (53 de 75) |
| Precisão | 0,9636 |
| F1 | 0,8154 |
| Matriz (TN, FP, FN, TP) | 56.885 / 2 / 22 / 53 |

Leitura: a PR-AUC do stream (0,789) ficou acima da do holdout (0,760) e dentro do IC dele, sem sinal de degradação no período mais recente. Figuras: `a8_01_limiar.png`, `a8_02_confusao_antes_depois.png`, `a8_stream_confusion_matrix.png`, `a8_stream_pr_curve.png`. Origem: CONTEXTO S2.7–S2.8.

## 8. Diagnóstico de overfitting/underfitting e curva de aprendizado (A9)

**Já medido** (CONTEXTO S2.4–S2.6; `cmp_05_treino_validacao.png`):

| Modelo | PR-AUC treino (estrat. / temporal) | PR-AUC validação temporal | Holdout | Diagnóstico |
|---|---|---|---|---|
| logreg (baseline) | 0,721 / 0,686 | 0,7160 | 0,7330 | sem overfitting; underfitting (teto linear ~0,73) |
| random-forest (A6) | 1,000 / 1,000 | 0,7741 | 0,7589 | memoriza o treino; generaliza melhor que os outros mesmo assim |
| mlp | 0,993 / 0,999 | 0,7546 | 0,7194 | memoriza o treino |
| mlp-smote | 1,000 / 1,000 | 0,7313 | 0,7069 | memoriza; SMOTE piora no temporal |
| decision-tree | 0,878 / 0,867 | 0,6592 | 0,6915 | overfitting moderado e desempenho baixo |

**Curva de aprendizado** (comando `make learning-curve`, ou `python -m src.train learning_curve`): treina a RF campeã e a logística com 10%, 20%, 40%, 60%, 80% e 100% do desenvolvimento (sempre o trecho mais recente, para a distância até o holdout não mudar) e mede a PR-AUC no treino e no holdout, com IC 95%. Saídas: `reports/figs/a9_curva_aprendizado.png`, `reports/figs/a9_curva_aprendizado.csv` e a run `curva-aprendizado` no experimento `diagnostico`.

| Modelo | Fração | Linhas | Fraudes | PR-AUC treino | PR-AUC holdout [IC 95%] |
|---|---|---|---|---|---|
| RF (campeão) | 10% | 18.160 | 7 | 0,9821 | 0,6839 [0,544; 0,805] |
| RF (campeão) | 20% | 36.320 | 74 | 0,9966 | 0,6887 [0,552; 0,803] |
| RF (campeão) | 40% | 72.641 | 113 | 0,9965 | 0,7561 [0,625; 0,863] |
| RF (campeão) | 60% | 108.962 | 169 | 0,9929 | 0,7557 [0,624; 0,862] |
| RF (campeão) | 80% | 145.283 | 244 | 0,9942 | 0,7578 [0,623; 0,871] |
| RF (campeão) | 100% | 181.604 | 347 | 0,9961 | 0,7601 [0,626; 0,873] |
| logreg (baseline) | 10% | 18.160 | 7 | 0,9617 | 0,6596 [0,518; 0,787] |
| logreg (baseline) | 20% | 36.320 | 74 | 0,8466 | 0,5470 [0,396; 0,731] |
| logreg (baseline) | 40% | 72.641 | 113 | 0,7583 | 0,7334 [0,603; 0,841] |
| logreg (baseline) | 60% | 108.962 | 169 | 0,7833 | 0,7467 [0,611; 0,854] |
| logreg (baseline) | 80% | 145.283 | 244 | 0,7863 | 0,7330 [0,604; 0,841] |
| logreg (baseline) | 100% | 181.604 | 347 | 0,7255 | 0,7330 [0,601; 0,839] |

Origem: `python -m src.train learning_curve` (03/12/2026), experimento `diagnostico`, run `curva-aprendizado` (`e814a77da8d94699ac738c95c9e86e30`); `reports/figs/a9_curva_aprendizado.png` e `.csv`. Na fração 100%, os números reproduzem exatamente o holdout da RF otimizada (0,7601) e do baseline (0,7330).

**Leitura (diagnóstico):**
1. **A RF memoriza com qualquer tamanho de treino:** a PR-AUC no treino fica entre 0,98 e 1,00 em todas as frações, e a distância para o holdout (~0,24 com 100%) **não diminui** com mais dados. O overfitting é estrutural (árvores profundas memorizam as fraudes do treino), não falta de dados. Mesmo assim, a RF tem o melhor holdout de todos os modelos (A6), então a memorização não a prejudica no futuro; só não se converte em ganho.
2. **A logística está em underfitting:** a partir de 40% do desenvolvimento, treino e holdout ficam juntos e planos em ~0,73–0,79 (com 100%, 0,7255 × 0,7330). Mais dados não ajudam um modelo linear; o teto vem da fronteira linear (viés), como já indicado na A5.
3. **O holdout da RF estabiliza a partir de 40%:** sobe de 0,684–0,689 (10–20%) para 0,756 (40%) e fica em 0,756–0,760 até 100%. O ganho de 20% para 40% (+0,07) é menor que a largura dos ICs (~±0,13, 52 fraudes no holdout), então é só indicativo; a estabilidade de 40% a 100% (variação de 0,004) mostra que **mais dados do mesmo período dificilmente melhorariam o modelo**. Ganhos viriam de variáveis novas ou de mais fraudes (o desenvolvimento tem só 347), não de mais linhas.
4. **Cuidado com as frações pequenas:** os 10% mais recentes do desenvolvimento (horas 32 a 35 desde o início, manhã do 2º dia) têm só **7 fraudes**; os 20% incluem a madrugada do 2º dia, quando a taxa de fraude dispara (EDA, Fig. 3 e 4), e chegam a 74. Por isso a logística tem treino de 0,96 com 10% (7 positivos são fáceis de separar) e o ponto de 20% dela (0,547) é instável. As frações de 10% e 20% servem só para mostrar a tendência.

## 9. Operação ao vivo (MLOps)

- Aquisição: simulador publica o `stream.csv` no tópico `fraudazero/transactions` (QoS 1) a cada `SIM_INTERVAL_S` (padrão 0,5 s); o subscriber pontua via `POST /predict` e grava em `transactions`.
- Verificação da API com o campeão (CONTEXTO S2.7): 1ª fraude do stream → score 0,9333, `is_fraud=true`; 1ª legítima → score 2,0e-6. Scores idênticos aos do teste offline.
- Métricas ao vivo: dashboard (`http://localhost:8501`) e tarefa `monitor` da DAG (experimento `monitoramento`: `live_pr_auc`, `live_recall`, `live_precision`, `live_f1`, `score_failure_rate`, latência p50/p95). **Medido numa demo completa (03/12/2026):** clone limpo com o código do `main`, campeão servido desde a 1ª transação (limiar 0,468518), `SIM_INTERVAL_S=0.05`, uma volta inteira do stream (execução `1796319982` do simulador, de 14:46 a 15:34, ~20 transações por segundo). Métricas calculadas só sobre as transações dessa execução, com as mesmas fórmulas da tarefa `monitor`:

| Métrica ao vivo (56.962 transações, 75 fraudes) | Valor | Teste offline no `stream.csv` (§7) |
|---|---|---|
| PR-AUC | 0,7892 | 0,7892 |
| ROC-AUC | 0,9737 | 0,9737 |
| Recall | 0,7067 (53 de 75) | 0,7067 |
| Precisão | 0,9636 (53 de 55) | 0,9636 |
| F1 | 0,8154 | 0,8154 |
| Matriz (TN, FP, FN, TP) | 56.885 / 2 / 22 / 53 | 56.885 / 2 / 22 / 53 |
| Transações sem score | 0 (0,0%) | — |
| Latência da inferência (subscriber → API) | p50 18,2 ms · p95 20,7 ms | — |

**O sistema ao vivo reproduz o teste offline transação por transação:** os 56.962 scores gravados pelo pipeline (simulador → MQTT → subscriber → API → Postgres) são iguais aos do `stream_scores.csv` da run do campeão (maior diferença 2,2e-16, erro de arredondamento), e todos os rótulos batem. Nenhuma mensagem se perdeu (linhas 0 a 56.961 contínuas). As runs antigas de `monitoramento` no MLflow da máquina do Irvin **não** devem ser citadas: elas medem uma tabela pontuada quase toda pelo baseline.

## 10. Limitações (para o relatório)

- Holdout com só 52 fraudes: ICs de ~±0,13; diferenças entre os melhores modelos não são significativas.
- O holdout foi usado em várias decisões (modelo e limiar), por isso é levemente otimista; o `stream.csv` é a estimativa sem viés de seleção.
- 10 a 14 das 52 fraudes do holdout recebem score < 0,1 em todos os modelos: o recall com precisão útil tem teto de ~75–80% nesta base.
- Base anonimizada por PCA e com só ~48 h: pouca interpretação das variáveis e nenhuma sazonalidade além do ciclo diário.
- O rótulo do stream só existe porque a base é histórica; num sistema real ele chegaria com atraso (chargeback). Por isso o stream é usado só para monitorar e para o teste final, nunca para treinar.

## 11. Reprodução num clone limpo (`make experiments`)

DAG `fraudazero_experiments`, disparada numa stack recriada do zero (outra máquina, MLflow vazio, 03/12/2026). Serve para mostrar que os números acima saem do código, não de um MLflow específico.

- **A6 (`compare`, 48 min):** 8 das 9 runs reproduziram exatamente a tabela da §5 (estratificado, temporal, holdout com IC, recall, precisão e F1). A exceção é `mlp-smote`: holdout 0,7168 [0,578; 0,828] (documentado: 0,7069), estratificado 0,8522 ± 0,0129 (0,8496 ± 0,0118), temporal 0,7314 (0,7313). As sementes estão fixadas (`SMOTE(random_state=42)` e `MLPClassifier(random_state=42)`, em `src/train.py`), então a causa provável é o ambiente: a run original rodou no `.venv` do Windows e a reprodução, no contêiner Linux do Airflow, com outras builds das bibliotecas numéricas (BLAS com paralelismo), que somam em ordem diferente e mudam os últimos dígitos dos cálculos. No MLP, que treina por muitas iterações do gradiente, essas diferenças se acumulam; o SMOTE gera pontos sintéticos a partir de distâncias e também é sensível a elas. Nada muda nas conclusões: a RF continua em 1º, e o `mlp-smote` passaria do 5º para o 4º lugar no holdout, ainda dentro do IC dos outros.
- **A7 (`tune`, Random Forest com Optuna TPE, 2 h 33 min nesta máquina):** mesmo resultado da §6, padrão 0,7741 → melhor 0,8009 no trial 22, com os mesmos hiperparâmetros do `src/best_params.json`.
- **Campeão servido pela API:** holdout 0,7601 [0,626; 0,873] e baseline 0,7330 [0,601; 0,839], iguais à §7 e à §4; a primeira fraude do stream recebe score 0,93329, o mesmo da §9.
- O número da versão do modelo muda a cada stack recriada (aqui o campeão é a versão 2): por isso o relatório cita sempre o alias `champion`.
