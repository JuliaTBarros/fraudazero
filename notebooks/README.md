# Notebooks

- `01_eda.ipynb`: EDA do bootstrap dataset (`data/processed/train.csv`), com estatísticas descritivas, tratamento justificado e no mínimo 5 visualizações interpretadas.
- `02_experimentos.ipynb`: protocolo de validação e baseline (holdout temporal, 5-fold estratificado, estabilidade, limiares).
- `03_comparacao.ipynb`: comparação dos modelos (KNN, Árvore, Random Forest, AdaBoost, MLP), lida das runs do MLflow (gerado por `scripts/build_nb03.py`).

Antes do primeiro commit: `nbstripout --install` (remove as saídas dos notebooks e evita conflitos de merge).

**Entrega:** como o `nbstripout` remove as saídas, quem abrir os notebooks no GitHub não vê gráficos nem tabelas. Para a entrega, exporte cada notebook executado para HTML (`jupyter nbconvert --to html --execute notebooks/01_eda.ipynb --output-dir reports/notebooks`) e versione os HTML (o filtro do `nbstripout` só age em `.ipynb`). Precisa do dataset em `data/` e do MLflow de pé para o 03.
