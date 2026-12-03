# Notebooks executados

Versões dos notebooks com todas as saídas (tabelas e gráficos), para ler sem rodar nada: os `.ipynb` daqui abrem direto no GitHub e os `.html` no navegador. Os `.ipynb` em `notebooks/` ficam sem saída por causa do `nbstripout`; os daqui levam `keep_output: true` nos metadados, que o `nbstripout` respeita.

Gerar ou atualizar (serviços de pé, dataset em `data/raw/`): `make notebooks` (só os notebooks) ou `make experiments` (refaz também a comparação e a otimização, que o 03 e o 04 leem do MLflow). Veja `notebooks/README.md`.

- `01_eda.html`: EDA do bootstrap dataset
- `02_experimentos.html`: protocolo de validação, baseline e Leave-One-Out
- `03_comparacao.html`: comparação dos modelos (lê as runs de `comparacao` do MLflow)
- `04_otimizacao_campeao.html`: otimização, campeão, limiar, teste final e curva de aprendizado
