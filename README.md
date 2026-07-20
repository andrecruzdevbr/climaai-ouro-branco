# ClimaAI Ouro Branco

Aplicação de Machine Learning para estimar o risco de chuva na próxima hora em Ouro Branco, Minas Gerais. A interface utiliza um modelo final `Random Forest Classifier`, treinado e avaliado no notebook do projeto.

## Objetivo

O ClimaAI recebe medições meteorológicas atuais — como precipitação, temperatura, umidade, pressão, radiação e vento — e retorna:

- a classe prevista para a próxima hora;
- a probabilidade estimada de chuva;
- a classificação do risco como baixo, moderado ou alto;
- uma interpretação simples do resultado.

A interface apenas executa inferência. O modelo não é treinado novamente pelo Streamlit.

## Estrutura do projeto

```text
climaai-ouro-branco/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   └── dados_inmet_ouro_branco_2021_2026_consolidado.csv
│   └── processed/
│       └── dados_inmet_ouro_branco_2021_2026_modelagem.csv
├── models/
│   ├── modelo_chuva_random_forest.joblib
│   ├── imputador_chuva.joblib
│   ├── scaler_chuva.joblib
│   └── features_chuva.joblib
├── notebook/
│   └── climaai_ouro_branco_ml.ipynb
├── report/
├── requirements.txt
└── README.md
```

## Artefatos necessários

Os arquivos `.joblib` **ainda não estão presentes** na pasta `models/`. Antes de iniciar a interface, execute no notebook somente a etapa responsável por exportar os artefatos já treinados e salve estes quatro arquivos em `models/`:

- `modelo_chuva_random_forest.joblib`
- `imputador_chuva.joblib`
- `scaler_chuva.joblib`
- `features_chuva.joblib`

A aplicação não treina nem recria esses componentes. Se algum deles estiver ausente, a interface exibirá uma mensagem clara e manterá a previsão desabilitada.

## Instalação

Na raiz do projeto, crie e ative um ambiente virtual, se desejar, e instale as dependências:

```bash
pip install -r requirements.txt
```

## Execução

Com os quatro artefatos disponíveis em `models/`, execute na raiz:

```bash
streamlit run app/streamlit_app.py
```

O Streamlit informará o endereço local para acesso no navegador.

## Fluxo de previsão

1. A aplicação coleta as condições meteorológicas atuais.
2. As colunas são organizadas exatamente na ordem salva em `features_chuva.joblib`.
3. O imputador trata valores conforme o pipeline treinado.
4. O scaler aplica a transformação usada no treinamento.
5. O Random Forest retorna a classe e a probabilidade de chuva.

As variáveis `precipitacao_proxima_hora_mm` e `chuva_proxima_hora` não são usadas como entradas.

## Métricas do modelo

- Acurácia: 0,9425
- Precisão: 0,7170
- Recall: 0,4716
- F1-Score: 0,5690
- AUC: 0,9150

## Aviso

Este é um projeto acadêmico. As previsões geradas não substituem informações, alertas ou recomendações de órgãos meteorológicos e autoridades oficiais.
