# Guia de montagem do Google Sites do FraudaZero

A especificação exige o link do Google Sites no `README.md`. Este guia traz tudo pronto para copiar e colar: configuração, conteúdo de cada página com o componente do Sites indicado, a lista de prints e o checklist de publicação.

**Regra dos números:** use só os números que estão aqui. Todos vêm de [`reports/resultados.md`](../reports/resultados.md), que registra a origem de cada um no MLflow. Onde ainda falta uma execução real, o texto traz `[TODO: inserir número]`.

**Tempo estimado de montagem:** ~1 h 30, com os prints já salvos em `docs/site_assets/`.

---

## 1. Identidade visual e configuração inicial

### Criar o site
1. Acesse sites.google.com com a conta da CESAR School e clique em **Em branco**.
2. Nome do arquivo e título do site: **FraudaZero**.
3. Em **Temas**, escolha **Simple** (o mais neutro: sem fundos decorados e com o cabeçalho limpo).
4. No tema Simple, clique em **Personalizar** (ícone de paleta) e defina a cor personalizada com o hex **#2F6F9F**, o azul de extrato do dashboard. Fundo: claro.
5. Estilo de fonte: o mais limpo e sem serifa que o tema oferecer. O Google Sites não tem a IBM Plex Sans do dashboard; não force uma fonte diferente por bloco.
6. **Configurações → Marca:** use o nome "FraudaZero" como logotipo de texto (sem imagem) e um favicon simples, se o grupo tiver.

### Paleta (a mesma do dashboard)

| Papel | Hex | Onde usar no site |
|---|---|---|
| Azul de extrato (cor do tema) | `#2F6F9F` | botões, links e títulos (o tema aplica sozinho) |
| Tinta (texto principal) | `#15232D` | texto (padrão do tema) |
| Névoa (fundo de seções) | `#F3F5F6` | fundo de seção "Ênfase 1" ou "Ênfase 2", se quiser alternar |
| Carmim (fraude) | `#B42318` | só aparece nos prints e gráficos; não use em texto do site |
| Verde (protegido/saudável) | `#1E7B4F` | só aparece nos prints; não use em texto do site |

Regra simples: no site, texto e botões ficam no azul e no padrão do tema. O vermelho e o verde aparecem só dentro dos prints, onde têm significado (fraude e "protegido").

### Menu superior (5 páginas)

| Ordem | Página | O que responde |
|---|---|---|
| 1 | **Início** | O que é a solução e o resultado principal |
| 2 | **Arquitetura & MLOps** | Como o dado passa do sistema embarcado até o dashboard |
| 3 | **Dados & Modelagem** | EDA, validação, comparação de modelos e campeão |
| 4 | **Sistema em Funcionamento** | Prints do dashboard, da API, do Airflow e do MLflow |
| 5 | **Documentação & Equipe** | Relatório SBC, repositório, slides e integrantes |

Em **Configurações → Navegação**, deixe o modo **Superior**. Crie as páginas pelo painel **Páginas** (lado direito), nesta ordem.

---

## 2. Conteúdo página por página

Legenda dos componentes: os nomes entre colchetes são os do painel **Inserir** e **Layouts** do Google Sites.

### Página 1 — Início

**[Cabeçalho do tipo "Banner"]**
- Título: `FraudaZero`
- Subtítulo:
  > Detecção de fraude em transações de cartão, em tempo real e de ponta a ponta.
- Imagem de fundo: `docs/site_assets/01_dashboard_home.png` (com a opção **Ajustar → Escurecer** do cabeçalho para o texto ficar legível) ou fundo liso na cor do tema.

**[Caixa de texto]**
> O FraudaZero recebe transações de um sistema embarcado simulado por MQTT, pontua cada uma com um modelo de aprendizado de máquina servido por API e mostra num painel ao vivo quanto foi protegido, quanto escapou e quantos clientes legítimos foram incomodados. Todo o ciclo, dos dados ao modelo em produção, sobe com um único comando em Docker.
>
> Projeto da disciplina Aprendizado de Máquina, CESAR School, 2026.6.

**[Layout de 3 colunas: só texto]** — o resultado no teste final, com transações que o modelo nunca viu:

| Coluna 1 | Coluna 2 | Coluna 3 |
|---|---|---|
| **0,789** | **71%** | **96%** |
| PR-AUC no teste final (56.962 transações) | das fraudes detectadas (53 de 75) | de precisão nos alertas (2 falsos alarmes) |

**[Layout de 2 colunas: imagem à esquerda + texto à direita]**
- Imagem: `docs/site_assets/02_dashboard_simulador.png`
- Texto:
  > **Um painel para quem opera.** O dashboard traduz o modelo em dinheiro e em clientes: fraudes bloqueadas, fraudes que passaram e compras legítimas barradas por engano. Um simulador de limiar mostra, na hora, o custo de detectar mais fraudes.

**[Botão]** `Ver o sistema funcionando` → página 4.
**[Botão]** `Ler o relatório (SBC)` → página 5, seção do relatório.
**[Botão]** `Repositório no GitHub` → `https://github.com/JuliaTBarros/fraudazero`

---

### Página 2 — Arquitetura & MLOps

**[Caixa de texto: título]** `Do sensor ao painel`

**[Imagem, largura total]** `docs/site_assets/03_arquitetura.png`
Legenda:
> Fluxo da solução: o simulador publica no MQTT, o subscriber pontua na API e grava no Postgres, o Airflow orquestra o treino, o MLflow versiona o modelo e o dashboard mostra tudo ao vivo.

**[Layout de 3 colunas: imagem + título + texto]** (use ícones simples ou deixe sem imagem)

| Aquisição | Orquestração e rastreamento | Serviço e visualização |
|---|---|---|
| **Sistema embarcado e MQTT.** Um simulador reproduz o fluxo de transações e publica cada uma no broker Mosquitto (tópico `fraudazero/transactions`, QoS 1). Um subscriber consome, chama a API e grava no Postgres. | **Airflow e MLflow.** A DAG diária valida e prepara os dados, treina o baseline e o campeão e recarrega a API. Uma segunda DAG mede as métricas ao vivo de hora em hora. Cada treino fica registrado no MLflow com parâmetros, métricas, gráficos e o modelo. | **API e dashboard.** A API FastAPI serve o modelo `fraudazero@champion` com o limiar gravado na própria versão. O dashboard Streamlit mostra o balanço financeiro, os scores, o simulador de limiar e a saúde dos serviços. |

**[Layout de 2 colunas: texto à esquerda + imagem à direita]**
- Texto:
  > **Um comando, oito serviços.** `make up` sobe broker MQTT, Postgres, MLflow, Airflow, API, subscriber, simulador e dashboard com Docker Compose. `make verify` confere a stack inteira e imprime um checklist.
- Imagem: `docs/site_assets/09_terminal_make_verify.png`

**[Layout de 2 colunas: imagem à esquerda + texto à direita]**
- Imagem: `docs/site_assets/05_airflow_dag_verde.png`
- Texto:
  > **Pipeline idempotente.** `ingest → prepare → baseline → final → reload_api`. Cada etapa pula o que já está feito, então a execução diária não retreina à toa. O limiar escolhido na validação viaja junto com o modelo, como tag no MLflow.

---

### Página 3 — Dados & Modelagem

**[Caixa de texto: título]** `Dados`
> Base pública Credit Card Fraud Detection (ULB/Kaggle): 284.807 transações de cartões europeus em ~48 horas, com **492 fraudes (0,17%)**. As variáveis V1 a V28 vêm anonimizadas por PCA. Os primeiros 80% no tempo (227.845 transações) formam a base de treino; os últimos 20% (56.962) viram o fluxo do simulador e o teste final.

**[Carrossel de imagens]** com legenda em cada imagem:
1. `reports/figs/eda_01_classes.png` — "417 fraudes contra 227.428 legítimas no treino: acurácia não serve como métrica."
2. `reports/figs/eda_02_amount.png` — "37,6% das fraudes valem até 1,50: o padrão do 'teste de cartão'."
3. `reports/figs/eda_04_hora_do_dia.png` — "Às 2h da manhã, 1,71% das transações são fraude, contra 0,18% na média."
4. `reports/figs/eda_05_correlacao.png` — "V17, V14, V12 e V10 são as variáveis mais ligadas à fraude."

**[Caixa de texto: título]** `Como validamos`
> - **Métrica principal: PR-AUC.** Com 0,17% de fraudes, um modelo que nunca acusa fraude acerta 99,8%; a PR-AUC mede o equilíbrio entre detectar fraudes e não gerar alarmes falsos.
> - **Três conjuntos, um papel cada:** desenvolvimento (validação cruzada e otimização), holdout temporal (escolha do modelo e do limiar) e o fluxo final (teste único).
> - **Validação cruzada estratificada e temporal.** A estratificada superestima os modelos flexíveis em até 0,12 de PR-AUC, porque fraudes vêm em rajadas no tempo; a temporal treina sempre no passado.
> - **Leave-One-Out descartado:** seriam 227 mil treinos (16 a 23 horas só para o modelo mais simples) e não há PR-AUC com uma única linha de validação.

**[Layout de 2 colunas: imagem à esquerda + texto à direita]**
- Imagem: `reports/figs/cmp_03_curvas_pr.png`
- Texto:
  > **Seis famílias comparadas.** Regressão logística (baseline), KNN, Árvore de Decisão, Random Forest, AdaBoost e MLP, todos no mesmo protocolo. A Random Forest liderou no holdout (PR-AUC 0,759) e na validação temporal (0,774).

**[Layout de 2 colunas: texto à esquerda + imagem à direita]**
- Texto:
  > **Otimização com Optuna.** TPE contra Random Search na Random Forest, com o mesmo espaço e o mesmo orçamento de 30 tentativas. O TPE chegou a 0,801 na validação temporal; o que mais pesou foi deixar de dar peso extra às fraudes (`class_weight`).
- Imagem: `reports/figs/opt_random-forest_historico.png`

**[Caixa de texto: título]** `O campeão`
> **Random Forest otimizada**, com limiar de decisão 0,468518 (o que maximiza o F1 no holdout).

| Teste final (56.962 transações, 75 fraudes) | Valor |
|---|---|
| PR-AUC | 0,789 (IC 95%: 0,696 a 0,872) |
| Recall | 70,7% (53 de 75 fraudes) |
| Precisão | 96,4% (2 falsos alarmes) |
| F1 | 0,815 |

(Use o componente **[Tabela]** do Google Docs incorporado ou recrie como 2 colunas de texto; o Sites não tem tabela nativa.)

**[Layout de 2 colunas: duas imagens]**
- `reports/figs/a8_stream_confusion_matrix.png` — "Matriz de confusão no teste final."
- `docs/site_assets/12_curva_aprendizado.png` — "Curva de aprendizado: treino × holdout conforme cresce a base de treino." Leitura: `[TODO: inserir número]` (sair de `reports/figs/a9_curva_aprendizado.csv` depois do `make learning-curve`).

**[Botão]** `Notebooks executados (HTML)` → `https://github.com/JuliaTBarros/fraudazero/tree/main/reports/notebooks`

---

### Página 4 — Sistema em Funcionamento

**[Caixa de texto]**
> Prints da solução rodando, na ordem do fluxo do dado. Todos foram capturados com a stack completa de pé (`make verify` com 6 de 6 checagens).

**[Carrossel de imagens]** (um slide por print, com a legenda da tabela da seção 3):
`01_dashboard_home`, `02_dashboard_simulador`, `04_dashboard_infra`, `05_airflow_dag_verde`, `06_mlflow_experimentos`, `07_mlflow_artefatos`, `08_api_swagger_predict`, `09_terminal_make_verify`.

**[Layout de 2 colunas: imagem à esquerda + texto à direita]**
- Imagem: `docs/site_assets/02_dashboard_simulador.png`
- Texto:
  > **O custo de detectar mais.** Ao baixar o limiar de 0,47 para perto de 0,04, o recall no holdout sobe de 71% para 81%, mas os falsos alarmes saltam de 2 para 95. O simulador mostra esse trade-off ao vivo, sem mexer na API.

**[YouTube]** ou **[Drive]** — vídeo de 2 a 3 minutos da demo: `[TODO: inserir link do vídeo]`

---

### Página 5 — Documentação & Equipe

**[Caixa de texto: título]** `Relatório técnico (formato SBC)`

> `[ESPAÇO ABERTO: Resumo / Abstract do Relatório SBC]`
>
> _Cole aqui o resumo do relatório (até ~150 palavras). Componente: [Caixa de texto]._

> `[ESPAÇO ABERTO: Incorporação (Embed) do PDF do Relatório SBC via Google Drive]`
>
> _Suba o PDF para o Google Drive, compartilhe como "Qualquer pessoa com o link" e use **Inserir → Drive** para incorporar o arquivo. Ajuste a altura do bloco para mostrar a primeira página inteira._

**[Botão]** `Baixar o relatório (PDF)` → `[TODO: inserir link do PDF no Drive]`

> `[ESPAÇO ABERTO: Principais Conclusões e Trabalhos Futuros do Relatório]`
>
> _Cole aqui 3 a 5 tópicos curtos da conclusão do relatório. Componente: [Caixa de texto]._

**[Caixa de texto: título]** `Apresentação`

> `[ESPAÇO ABERTO: Link para os Slides da Apresentação Final]`
>
> _Use **Inserir → Apresentações** (Google Slides) ou um [Botão] para o link dos slides._

**[Caixa de texto: título]** `Código`
> Todo o código, os notebooks e as instruções de execução estão no repositório. Para rodar: baixe a base do Kaggle em `data/raw/` e execute `make up`.

**[Botão]** `Repositório no GitHub` → `https://github.com/JuliaTBarros/fraudazero`

**[Caixa de texto: título]** `Equipe`

| Integrante | GitHub |
|---|---|
| Irvin Amilcar | [@IrvinAmilcar](https://github.com/IrvinAmilcar) |
| Jeronimo Rossi | `[TODO: inserir @usuário]` |
| Julia Torres de Barros | [@JuliaTBarros](https://github.com/JuliaTBarros) |
| Matheus Martins Veríssimo | `[TODO: inserir @usuário]` |
| Vinícius José Matias Marques | `[TODO: inserir @usuário]` |

(Mantenha igual à tabela do `README.md`. Componente: [Layout de 5 colunas] com nome + link, ou uma [Caixa de texto] com a lista.)

> Projeto da disciplina Aprendizado de Máquina — CESAR School, 2026.6.

---

## 3. Prints e figuras (checklist visual)

Salve tudo em `docs/site_assets/` com estes nomes. Capture em janela de navegador de ~1440 px de largura, zoom 100%, tema claro, sem abas pessoais nem barra de favoritos visível.

| ✓ | Arquivo | O que precisa aparecer | Legenda para o site |
|---|---|---|---|
| ☐ | `01_dashboard_home.png` | Dashboard na aba **Operação ao vivo**: pílulas de status todas verdes, a frase-resumo, o balanço e os dois gráficos. Pelo menos algumas fraudes na janela | Operação ao vivo: quanto foi protegido, quanto escapou e quantos clientes legítimos foram barrados |
| ☐ | `02_dashboard_simulador.png` | Aba **Modelo e limiar** com o slider movido para ~0,05, o quadro de decisões e o histograma com a linha do limiar | Simulador de limiar: detectar mais fraudes custa mais alarmes falsos |
| ☐ | `03_arquitetura.png` | Diagrama do README (mermaid) exportado em PNG pelo mermaid.live | Arquitetura: do sistema embarcado ao dashboard |
| ☐ | `04_dashboard_infra.png` | Aba **Infraestrutura**: lista de serviços e gráfico de latência | Saúde da solução em tempo de execução |
| ☐ | `05_airflow_dag_verde.png` | Airflow, DAG `fraudazero_pipeline` na visão **Graph**, as 5 tarefas verdes | Pipeline de dados e treino orquestrado no Airflow |
| ☐ | `06_mlflow_experimentos.png` | MLflow com a lista de experimentos (`baseline`, `comparacao`, `otimizacao`, `campeao`, `diagnostico`, `monitoramento`) e as runs de `comparacao` | Experimentos rastreados no MLflow |
| ☐ | `07_mlflow_artefatos.png` | Run `random-forest-champion`, aba **Artifacts**, com a curva PR ou a importância das variáveis aberta | Cada run guarda parâmetros, métricas, gráficos e o modelo |
| ☐ | `08_api_swagger_predict.png` | Swagger (`localhost:8000/docs`), `POST /predict` executado com a resposta `score`, `is_fraud` e `threshold` visível | API de inferência respondendo uma transação |
| ☐ | `09_terminal_make_verify.png` | Terminal com o `make verify` terminando em "6 de 6 checagens passaram" | Validação ponta a ponta da stack |
| ☐ | `10_eda_classes.png` | Cópia de `reports/figs/eda_01_classes.png` | 0,18% de fraudes: acurácia não serve |
| ☐ | `11_comparacao_curvas_pr.png` | Cópia de `reports/figs/cmp_03_curvas_pr.png` | Curvas precisão × recall dos modelos no holdout temporal |
| ☐ | `12_curva_aprendizado.png` | Cópia de `reports/figs/a9_curva_aprendizado.png` (depois do `make learning-curve`) | Curva de aprendizado do campeão e do baseline |
| ☐ | `13_teste_final_confusao.png` | Cópia de `reports/figs/a8_stream_confusion_matrix.png` | Teste final: 53 de 75 fraudes detectadas com 2 falsos alarmes |

Dica: para os prints do dashboard, rode com `SIM_INTERVAL_S=0.05` por ~15 minutos antes (ver `docs/DEMO.md`), para haver fraudes na janela.

---

## 4. Checklist final de publicação

- [ ] Todas as 5 páginas criadas, na ordem do menu, sem páginas vazias.
- [ ] Nenhum `[TODO: ...]` ou `[ESPAÇO ABERTO: ...]` sobrando no site publicado (exceto se o relatório ainda não estiver pronto).
- [ ] **Publicar → Gerenciar → Quem pode ver**: "Qualquer pessoa" (ou "Qualquer pessoa com o link"). Teste abrindo o link numa janela anônima.
- [ ] O PDF do relatório no Drive está compartilhado como "Qualquer pessoa com o link" (senão o embed aparece bloqueado para o professor).
- [ ] Os slides e o vídeo também estão com acesso por link.
- [ ] Teste no notebook (janela cheia) e no celular (**Visualizar → telefone** no editor e, depois, no próprio aparelho): textos legíveis, carrosséis funcionando, botões clicáveis.
- [ ] Todos os botões levam ao destino certo (GitHub, PDF, slides, páginas internas).
- [ ] Números iguais aos de `reports/resultados.md` e aos do relatório.
- [ ] Link publicado colado no `README.md`, no lugar do TODO de "Site do projeto", e commitado.
