# Notebooks executados (HTML)

Versões dos notebooks com todas as saídas (tabelas e gráficos), para ler no navegador sem rodar nada. Os `.ipynb` em `notebooks/` ficam sem saída por causa do `nbstripout`.

Gerar ou atualizar (serviços de pé, dataset em `data/raw/`): `make notebooks`. Veja `notebooks/README.md`.

- `01_eda.html`: EDA do bootstrap dataset
- `02_experimentos.html`: protocolo de validação, baseline e Leave-One-Out
- `03_comparacao.html`: comparação dos modelos (precisa das runs de `comparacao` no MLflow)
- `04_otimizacao_campeao.html`: otimização, campeão, limiar, teste final e curva de aprendizado
