# Notebooks

- `01_eda.ipynb`: EDA do bootstrap dataset (`data/processed/train.csv`), com estatísticas descritivas, tratamento justificado e no mínimo 5 visualizações interpretadas.
- `02_experimentos.ipynb`: protocolo de validação e baseline (holdout temporal, 5-fold estratificado, estabilidade, limiares).
- `03_comparacao.ipynb`: comparação dos modelos (KNN, Árvore, Random Forest, AdaBoost, MLP), lida das runs do MLflow, com curvas PR e ROC, matrizes de confusão e treino × validação (gerado por `scripts/build_nb03.py`).
- `04_otimizacao_campeao.ipynb`: otimização de hiperparâmetros (Optuna TPE × Random Search), campeão, limiar, teste final no stream e curva de aprendizado (gerado por `scripts/build_nb04.py`; roda sem dataset e sem MLflow).

Antes do primeiro commit: `nbstripout --install` (remove as saídas dos notebooks e evita conflitos de merge).

**Entrega:** como o `nbstripout` remove as saídas, quem abrir os notebooks no GitHub não vê gráficos nem tabelas. Por isso as versões executadas ficam em HTML em `reports/notebooks/` (o filtro do `nbstripout` só age em `.ipynb`). Para gerar ou atualizar, com os serviços de pé e o dataset em `data/raw/`: `make notebooks` (comando equivalente sem `make` no README). O 03 lê as runs de `comparacao` do MLflow: gere-o na máquina que tem esse histórico.
