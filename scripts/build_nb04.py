"""Monta notebooks/04_otimizacao_campeao.ipynb (A7, A8 e A9). Uso: python scripts/build_nb04.py .

O notebook não treina nada: mostra as figuras já geradas em reports/figs/ (pelo `tune`, pelo
scripts/a8_campeao.py, pelo `stream_test` e pelo `learning_curve`), lê src/best_params.json e, se o
MLflow estiver de pé, confere as métricas direto das runs. Os números do texto vêm de docs/CONTEXTO.md
(S2.6 e S2.7), que registra essas execuções.
"""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
cells = []


def md(src):
    cells.append(("markdown", src.strip("\n")))


def code(src):
    cells.append(("code", src.strip("\n")))


md("""
# FraudaZero — 04. Otimização de hiperparâmetros, campeão e diagnóstico (A7, A8 e A9)

Continua o `03_comparacao.ipynb`. Os finalistas da A6 foram a **Random Forest** e o **MLP**. Aqui ficam:

1. **A7:** estratégia de otimização, espaço de busca e resultados (Optuna TPE × Random Search);
2. **A8:** escolha do campeão, do limiar de decisão e o **teste final, único, no `stream.csv`**;
3. **A9:** curva de aprendizado (overfitting, underfitting e efeito do tamanho do treino).

Este notebook **não treina nada**: mostra as figuras já geradas em `reports/figs/` e lê `src/best_params.json`. Com o MLflow de pé, a seção 4 confere as métricas direto das runs. Para regenerar as figuras: `python -m src.train tune random-forest mlp-smote`, `python scripts/a8_campeao.py` (analisa o `champion` atual; para escolher um campeão novo, `--run <run_id> --modelo random-forest`), `python -m src.train final`, `python -m src.train stream_test` e `make learning-curve`.
""")
code("""
import json
import os
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIGS = ROOT / "reports" / "figs"


def show(name, width=760):
    path = FIGS / name
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"(figura {name} ainda não gerada)")


best = json.loads((ROOT / "src" / "best_params.json").read_text())
pd.DataFrame(
    {
        name: {
            "estratégia vencedora": m["strategy"],
            "CV temporal (padrão A6)": round(m["default_cv_pr_auc"], 4),
            "CV temporal (otimizado)": round(m["cv_pr_auc"], 4),
            "ganho": round(m["cv_pr_auc"] - m["default_cv_pr_auc"], 4),
        }
        for name, m in best["models"].items()
    }
).T
""")
md("""
## 1. Estratégia de otimização (A7)

- **Optuna TPE** nos dois finalistas: o TPE usa os trials anteriores para propor os próximos, o que rende mais por trial quando cada trial custa 5 treinos.
- **Random Search** (o `RandomSampler` do Optuna) também na Random Forest, com o **mesmo espaço, os mesmos splits, o mesmo objetivo e o mesmo orçamento** (30 trials): só o amostrador muda, então a comparação é justa.
- **Objetivo:** PR-AUC média do **5-fold temporal no conjunto de desenvolvimento**. O estratificado não serve como objetivo porque premia memorização (notebook 03, seção 4). O holdout não entra na busca: só confere a melhor configuração no fim.
- **O 1º trial de cada estudo é a configuração padrão da A6**, então o ganho é medido nos mesmos splits.
- **30 trials por estratégia** foi o limite do tempo disponível (de 1 a 2 min por trial). Os trials ficam num SQLite do Optuna (`data/optuna.db`), e o estudo é retomado se o processo cair.
- Tudo registrado no experimento `otimizacao` do MLflow: uma run por estudo (com `trials.csv`), uma run-filha por trial e as runs `*-tuned` com a melhor configuração avaliada no protocolo completo.

| Modelo | Hiperparâmetro | Espaço | Padrão da A6 |
|---|---|---|---|
| RF | `n_estimators` | 100–400, passo 50 | 200 |
| RF | `max_depth` | {None, 8, 12, 16, 24} | None |
| RF | `min_samples_leaf` | 1–20 (escala log) | 1 |
| RF | `max_features` | {"sqrt", 0,3, 0,5} | "sqrt" |
| RF | `class_weight` | {"balanced", "balanced_subsample", None} | "balanced" |
| MLP | proporção do SMOTE | 0,01–0,5 (log) | 0,1 |
| MLP | `hidden_layer_sizes` | {(32), (64, 32), (128, 64), (128, 64, 32)} | (64, 32) |
| MLP | `alpha` | 1e-6–1e-2 (log) | 1e-4 |
| MLP | `learning_rate_init` | 1e-4–1e-2 (log) | 1e-3 |
| MLP | `batch_size` | {100, 200, 500} | 200 |
""")
code("""
show("opt_random-forest_historico.png")
""")
md("""
**Leitura (Random Forest, TPE × Random Search).** As duas buscas partem do padrão da A6 (0,7741) e chegam a valores finais praticamente iguais: **0,8009 no TPE** e 0,7991 no Random Search, os dois no trial 22. A diferença está na consistência: nos trials 10 a 29 (antes disso, com a mesma semente, os dois amostradores sorteiam os mesmos pontos), a média do TPE foi 0,794 contra 0,781, e o TPE teve 14 trials ≥ 0,795 contra 4 do Random Search. Com orçamento pequeno, os dois chegam perto do topo, mas o TPE explora melhor a região boa.
""")
code("""
show("opt_random-forest_importancia.png", width=600)
""")
md("""
**Leitura.** Na Random Forest, quase toda a variação vem do **`class_weight`** (importância fANOVA de 0,97). Sem pesos de classe, a média dos trials é 0,797; com `balanced`, 0,773. Com ~500 vezes mais peso por fraude, cada fraude do treino vira uma região inteira da árvore e o modelo memoriza fraudes que não se repetem no futuro. A melhor configuração: **400 árvores, `max_depth=24`, `min_samples_leaf=2`, `max_features=0.3`, `class_weight=None`**.
""")
code("""
show("opt_mlp-smote_historico.png")
show("opt_mlp-smote_importancia.png", width=600)
""")
md("""
**Leitura (MLP).** O TPE leva o MLP de 0,7313 para **0,7587** no temporal. O hiperparâmetro que mais importa é a **taxa de aprendizado** (importância de 0,67): treinar mais devagar (`learning_rate_init` ≈ 1,4e-4) reduz a memorização. A proporção de SMOTE escolhida (0,017) é praticamente "sem SMOTE", o que confirma a conclusão da A6.

| Modelo | Temporal: padrão → otimizado | Holdout: padrão → otimizado |
|---|---|---|
| Random Forest (TPE) | 0,7741 → **0,8009** | 0,7589 → **0,7601** |
| MLP (TPE) | 0,7313 → 0,7587 | 0,7069 → 0,7219 |

**Análise crítica.** O ganho no holdout é **pequeno e dentro do ruído** (+0,001 na RF, +0,015 no MLP, contra +0,027 no temporal). Parte do ganho na CV é otimismo de seleção (o melhor de 30 trials num objetivo com desvio de ~0,10). A otimização melhorou a **calibração** dos scores da RF (ROC-AUC de 0,927 para 0,951), mais do que o ranking no topo, que é o que a PR-AUC mede.
""")
md("""
## 2. Campeão e limiar de decisão (A8)

| Candidato | Holdout PR-AUC [IC 95%] | Temporal |
|---|---|---|
| **random-forest-tuned** | **0,7601** [0,626; 0,873] | **0,8009 ± 0,1048** |
| random-forest (A6) | 0,7589 [0,619; 0,870] | 0,7741 ± 0,1225 |
| logreg (baseline) | 0,7330 [0,601; 0,839] | 0,7160 ± 0,1426 |
| mlp-smote-tuned | 0,7219 [0,580; 0,833] | 0,7587 ± 0,0974 |

**Campeão: Random Forest otimizada**, a melhor nas duas estimativas de desempenho futuro (holdout e temporal) e a mais consistente entre os blocos temporais. **Ressalva:** com 52 fraudes no holdout, a vantagem sobre a logística e o MLP não é estatisticamente significativa; a escolha se apoia na consistência das três estimativas, não num único número.

**Limiar:** o que **maximiza o F1 da classe fraude** na curva PR do holdout, com os scores do modelo treinado só no desenvolvimento: **0,468518**. Ele vai como tag `threshold` da versão do modelo no MLflow, e a API o aplica por padrão.
""")
code("""
show("a8_01_limiar.png")
show("a8_02_confusao_antes_depois.png")
""")
md("""
**Leitura.** Entre ~0,22 e ~0,47 a curva tem um platô: o recall fica em ~0,73 e a precisão sobe de 0,81 para 0,95. O limiar escolhido recupera uma fraude em relação ao 0,5 (37 contra 36 de 52) **sem nenhum falso alarme a mais** (2 nos dois). Um segundo ponto de operação, com recall ≥ 0,80, exigiria limiar 0,039: 5 fraudes a mais ao custo de 93 falsos alarmes a mais (precisão de 0,31). Ele fica registrado como alternativa para um cenário com analistas revisando alertas.
""")
md("""
## 3. Generalização: teste final no `stream.csv`

O campeão foi retreinado em todo o `train.csv` (modelo `fraudazero`, alias `champion`) e avaliado **uma única vez** nas 56.962 transações do stream (75 fraudes), que nunca participaram de nenhuma escolha.
""")
code("""
show("a8_stream_confusion_matrix.png", width=420)
show("a8_stream_pr_curve.png", width=460)
""")
md("""
| Métrica no stream | Valor |
|---|---|
| **PR-AUC** | **0,7892** [IC 95% 0,696; 0,872] |
| Recall | 0,7067 (53 de 75) |
| Precisão | 0,9636 (2 falsos alarmes em ~57 mil) |
| F1 | 0,8154 |

**Leitura.** A PR-AUC no stream (0,789) ficou **acima** da do holdout (0,760) e dentro do intervalo de confiança dele: não há sinal de degradação no período mais recente. Recall e precisão repetem o padrão do holdout (~71% das fraudes, com 2 falsos alarmes). O modelo **generaliza** para dados posteriores no tempo.
""")
md("""
## 4. Conferência no MLflow (opcional)

Com a stack de pé, esta célula lê as métricas direto das runs. Sem o MLflow, ela só avisa.
""")
code("""
import urllib.request

uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
try:
    urllib.request.urlopen(f"{uri}/health", timeout=3)  # sem isto, o cliente do MLflow insiste por minutos
    import mlflow

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["otimizacao", "campeao"])
    cols = {
        "tags.mlflow.runName": "run",
        "metrics.pr_auc": "holdout PR-AUC",
        "metrics.cv_temporal_valid_pr_auc_mean": "temporal",
        "metrics.stream_pr_auc": "stream PR-AUC",
    }
    runs = runs[runs["metrics.pr_auc"].notna()][[c for c in cols if c in runs]]
    display(runs.rename(columns=cols).round(4))
except Exception as exc:  # noqa: BLE001
    print(f"MLflow indisponível ({exc.__class__.__name__}); as figuras acima bastam.")
""")
md("""
## 5. Curva de aprendizado (A9)

`make learning-curve` treina o campeão e o baseline com 10% a 100% do desenvolvimento (sempre o trecho **mais recente**, para a distância no tempo até o holdout ser a mesma) e mede a PR-AUC no treino e no holdout, com IC 95%.

Como ler: treino muito acima do holdout = **overfitting**; os dois juntos e baixos = **underfitting**; holdout ainda subindo no fim = mais dados ajudariam. A célula abaixo calcula a leitura a partir do CSV gerado, então os números são sempre os da última execução.
""")
code("""
show("a9_curva_aprendizado.png", width=900)
csv = FIGS / "a9_curva_aprendizado.csv"
if csv.exists():
    curve = pd.read_csv(csv)
    display(curve.round(4))
    for model, g in curve.groupby("model", sort=False):
        g = g.sort_values("n_train")
        last, prev = g.iloc[-1], g.iloc[-2]
        gap = last.train_pr_auc - last.valid_pr_auc
        half_ci = (last.valid_pr_auc_ci_high - last.valid_pr_auc_ci_low) / 2
        print(
            f"{model}: com {last.n_train:,} linhas, treino {last.train_pr_auc:.3f} e holdout "
            f"{last.valid_pr_auc:.3f} (distância {gap:+.3f}); de {prev.fraction:.0%} para 100% o holdout "
            f"variou {last.valid_pr_auc - prev.valid_pr_auc:+.3f} (meia largura do IC: ±{half_ci:.3f})."
        )
else:
    print("Rode `make learning-curve` para gerar a curva.")
""")
md("""
**Diagnóstico já medido nas runs da A6 (notebook 03, seção 8):** a regressão logística não passa de ~0,72 nem no treino (underfitting: o limite é o modelo linear, não a quantidade de dados); RF e MLP chegam a ~1,0 no treino e ficam em ~0,75–0,80 na validação temporal (memorizam, mas ainda generalizam melhor que os outros). Na curva de aprendizado, qualquer variação do holdout menor que a meia largura do IC (~±0,13, por causa das 52 fraudes) deve ser lida como estabilidade, não como tendência.

## 6. Conclusão

- **Validação:** holdout temporal + 5-fold estratificado + 5-fold temporal, com o stream reservado para um teste único. Leave-One-Out é inviável (seriam 227 mil treinos, e não há métrica por fold).
- **Modelagem:** baseline + KNN, Árvore, Random Forest, AdaBoost e MLP comparados no mesmo protocolo; RF e MLP otimizados com Optuna; Random Search como base de comparação.
- **Campeão:** Random Forest otimizada, limiar 0,468518, **PR-AUC de 0,789 no stream**, com 71% das fraudes detectadas e 96% de precisão.
""")

nb = {
    "cells": [
        {
            "cell_type": t,
            "id": f"c{i}",
            "metadata": {},
            "source": s.splitlines(keepends=True),
        }
        | ({"execution_count": None, "outputs": []} if t == "code" else {})
        for i, (t, s) in enumerate(cells)
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "04_otimizacao_campeao.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("ok", out)
