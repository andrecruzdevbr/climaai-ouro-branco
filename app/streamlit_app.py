"""
ClimaAI Ouro Branco — Interface Streamlit
Estimativa do risco de chuva na próxima hora com Random Forest.
Apenas inferência: não treina nem altera o modelo.
"""

from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import json
import re
import ssl
import unicodedata

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuração da página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ClimaAI Ouro Branco",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

ARTIFACT_PATHS = {
    "modelo": MODELS_DIR / "modelo_chuva_random_forest.joblib",
    "imputador": MODELS_DIR / "imputador_chuva.joblib",
    "scaler": MODELS_DIR / "scaler_chuva.joblib",
    "features": MODELS_DIR / "features_chuva.joblib",
}

# Entradas disponíveis na interface (nunca incluir a variável-alvo)
INPUT_FEATURES = [
    "precipitacao_mm",
    "temperatura_c",
    "ponto_orvalho_c",
    "umidade_pct",
    "pressao_mb",
    "radiacao_kj_m2",
    "vento_direcao_graus",
    "vento_rajada_ms",
    "vento_velocidade_ms",
    "hora",
    "mes",
]

# Cenários prontos para preencher os campos rapidamente.
# Valores coerentes com o dataset da estação de Ouro Branco
# (pressão local na faixa aproximada de 887 a 911 mb).
SCENARIOS = {
    "Personalizado": {
        "precipitacao_mm": 0.0,
        "temperatura_c": 20.0,
        "ponto_orvalho_c": 16.0,
        "umidade_pct": 80.0,
        "pressao_mb": 900.0,
        "radiacao_kj_m2": 1000.0,
        "vento_direcao_graus": 160.0,
        "vento_rajada_ms": 5.0,
        "vento_velocidade_ms": 2.0,
        "hora": 12,
        "mes": 1,
    },
    "Dia seco": {
        "precipitacao_mm": 0.0,
        "temperatura_c": 25.0,
        "ponto_orvalho_c": 11.0,
        "umidade_pct": 45.0,
        "pressao_mb": 904.0,
        "radiacao_kj_m2": 2500.0,
        "vento_direcao_graus": 120.0,
        "vento_rajada_ms": 4.0,
        "vento_velocidade_ms": 2.0,
        "hora": 14,
        "mes": 7,
    },
    "Tempo úmido": {
        "precipitacao_mm": 0.0,
        "temperatura_c": 21.0,
        "ponto_orvalho_c": 18.0,
        "umidade_pct": 90.0,
        "pressao_mb": 899.0,
        "radiacao_kj_m2": 600.0,
        "vento_direcao_graus": 180.0,
        "vento_rajada_ms": 6.0,
        "vento_velocidade_ms": 3.0,
        "hora": 8,
        "mes": 12,
    },
    "Ambiente úmido": {
        "precipitacao_mm": 0.0,
        "temperatura_c": 19.0,
        "ponto_orvalho_c": 18.0,
        "umidade_pct": 96.0,
        "pressao_mb": 897.0,
        "radiacao_kj_m2": 200.0,
        "vento_direcao_graus": 90.0,
        "vento_rajada_ms": 9.0,
        "vento_velocidade_ms": 4.0,
        "hora": 18,
        "mes": 1,
    },
    "Chuva recente": {
        "precipitacao_mm": 2.0,
        "temperatura_c": 18.5,
        "ponto_orvalho_c": 18.0,
        "umidade_pct": 98.0,
        "pressao_mb": 896.0,
        "radiacao_kj_m2": 100.0,
        "vento_direcao_graus": 70.0,
        "vento_rajada_ms": 10.0,
        "vento_velocidade_ms": 4.5,
        "hora": 20,
        "mes": 12,
    },
    "Instabilidade forte": {
        "precipitacao_mm": 5.0,
        "temperatura_c": 18.5,
        "ponto_orvalho_c": 18.2,
        "umidade_pct": 99.0,
        "pressao_mb": 895.5,
        "radiacao_kj_m2": 50.0,
        "vento_direcao_graus": 80.0,
        "vento_rajada_ms": 14.0,
        "vento_velocidade_ms": 5.5,
        "hora": 23,
        "mes": 1,
    },
}

# Limites dos campos, coerentes com a escala do dataset
FIELD_LIMITS = {
    "precipitacao_mm": (0.0, 80.0),
    "temperatura_c": (0.0, 40.0),
    "ponto_orvalho_c": (-5.0, 30.0),
    "umidade_pct": (0.0, 100.0),
    "pressao_mb": (880.0, 920.0),
    "radiacao_kj_m2": (0.0, 5000.0),
    "vento_direcao_graus": (0.0, 360.0),
    "vento_rajada_ms": (0.0, 30.0),
    "vento_velocidade_ms": (0.0, 15.0),
    "hora": (0, 23),
    "mes": (1, 12),
}

# Estação automática INMET de Ouro Branco-MG
INMET_ESTACAO = "A513"
INMET_BASE_URL = "https://apitempo.inmet.gov.br"
LOCAL_DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "processed"
    / "dados_inmet_ouro_branco_2021_2026_modelagem.csv"
)
FONTE_REAL = "Dados reais atuais do INMET A513"
FONTE_LOCAL = "Último registro real do dataset local"
FONTE_SIMULACAO = "Simulação manual"
FONTES_DISPONIVEIS = [FONTE_REAL, FONTE_LOCAL, FONTE_SIMULACAO]

# Mapeamento INMET → features do modelo
INMET_FIELD_MAP = {
    "CHUVA": "precipitacao_mm",
    "TEM_INS": "temperatura_c",
    "PTO_INS": "ponto_orvalho_c",
    "UMD_INS": "umidade_pct",
    "PRE_INS": "pressao_mb",
    "RAD_GLO": "radiacao_kj_m2",
    "VEN_DIR": "vento_direcao_graus",
    "VEN_RAJ": "vento_rajada_ms",
    "VEN_VEL": "vento_velocidade_ms",
}

LABELS = {
    "precipitacao_mm": "Precipitação atual",
    "temperatura_c": "Temperatura",
    "ponto_orvalho_c": "Ponto de orvalho",
    "umidade_pct": "Umidade relativa",
    "pressao_mb": "Pressão atmosférica",
    "radiacao_kj_m2": "Radiação solar",
    "vento_direcao_graus": "Direção do vento",
    "vento_rajada_ms": "Rajada de vento",
    "vento_velocidade_ms": "Velocidade do vento",
    "hora": "Hora",
    "mes": "Mês",
}

UNITS = {
    "precipitacao_mm": "mm",
    "temperatura_c": "°C",
    "ponto_orvalho_c": "°C",
    "umidade_pct": "%",
    "pressao_mb": "mb",
    "radiacao_kj_m2": "kJ/m²",
    "vento_direcao_graus": "°",
    "vento_rajada_ms": "m/s",
    "vento_velocidade_ms": "m/s",
    "hora": "h",
    "mes": "",
}

ASSISTANT_NAME = "Brisa ClimaAI"

# Perguntas sobre horizonte futuro → NÃO usar o modelo
FUTURE_WEATHER_KEYWORDS = [
    "fim de semana",
    "final de semana",
    "amanhã",
    "amanha",
    "previsão do tempo",
    "previsao do tempo",
    "como estará o tempo",
    "como estara o tempo",
    "como vai estar o tempo",
    "como vai ficar o tempo",
    "próximos dias",
    "proximos dias",
    "próxima semana",
    "proxima semana",
    "sábado",
    "sabado",
    "domingo",
    "previsão para domingo",
    "previsao para domingo",
    "previsão para sábado",
    "previsao para sabado",
    "hoje à noite",
    "hoje a noite",
    "depois de amanhã",
    "depois de amanha",
]

FUTURE_WEATHER_ANSWER = (
    "Eu não consulto previsão meteorológica em tempo real e não consigo "
    "afirmar se vai chover amanhã ou no fim de semana. O ClimaAI estima "
    "apenas o risco de chuva na próxima hora com base nos dados informados "
    "na Previsão Guiada. Para previsão oficial, consulte INMET, Defesa Civil "
    "ou serviços meteorológicos atualizados."
)

# Perguntas sobre a próxima hora → usar o modelo com dados da Previsão Guiada
NEXT_HOUR_KEYWORDS = [
    "proxima hora",
    "próxima hora",
    "chove na proxima",
    "chove na próxima",
    "vai chover agora",
    "chove agora",
    "risco de chuva agora",
    "tem risco de chuva",
    "qual o risco de chuva",
    "qual a chance de chuva",
    "chance de chuva",
    "chove com esses dados",
    "previsão para a próxima hora",
    "previsao para a proxima hora",
    "previsão da próxima hora",
    "previsao da proxima hora",
    "risco agora",
    "chove daqui a pouco",
    "vai chover na proxima",
    "vai chover na próxima",
    "estimativa de chuva",
    "probabilidade de chuva",
]

# Intenção genérica de chuva: "vai chover?", "chove?", "pode chover?" etc.
# Sem menção a horizonte futuro, é interpretada como pergunta da próxima hora.
GENERIC_RAIN_KEYWORDS = [
    "vai chover",
    "sera que chove",
    "será que chove",
    "sera que vai chover",
    "será que vai chover",
    "tem chance de chuva",
    "acho que vai chover",
    "pode chover",
    "deve chover",
    "risco de chuva",
    "chance de chuva",
    "vai cair chuva",
    "cai chuva",
    "chove hoje",
    "vai dar chuva",
    "previsão de chuva",
    "previsao de chuva",
]

# Respostas educativas (sem chamar o modelo)
ASSISTANT_KNOWLEDGE = [
    {
        "keywords": [
            "diferença",
            "diferenca",
            "oficial e a do modelo",
            "oficial vs",
            "modelo e a oficial",
            "não é oficial",
            "nao e oficial",
        ],
        "priority": 48,
        "answer": (
            "Ótimo ponto — muita gente confunde as duas coisas.\n\n"
            "**Previsão oficial** (INMET, Defesa Civil, meteorologia profissional) "
            "usa radar, satélite, modelos atmosféricos e equipes especializadas.\n\n"
            "**Previsão do ClimaAI** estima a chance de chuva **só na próxima hora**, "
            "com base nos dados da Previsão Guiada. É um projeto acadêmico — "
            "**não substitui** a previsão oficial."
        ),
    },
    {
        "keywords": [
            "como usar",
            "previsão guiada",
            "previsao guiada",
            "usar a aba",
            "simulação",
            "simulacao",
            "cenário pronto",
            "cenario pronto",
        ],
        "priority": 38,
        "answer": (
            "Com prazer! Na aba **Previsão Guiada**:\n\n"
            "1. Escolha um cenário no menu lateral (ou Personalizado).\n"
            "2. Ajuste umidade, pressão, vento, hora, mês etc.\n"
            "3. Clique em **Calcular risco de chuva**.\n"
            "4. Veja probabilidade, risco e a explicação.\n\n"
            "Depois você também pode me perguntar: **chove na próxima hora?** "
            "— eu uso esses mesmos dados e o modelo treinado para responder."
        ),
    },
    {
        "keywords": [
            "alerta oficial",
            "alertas oficiais",
            "emite alerta",
            "aviso oficial",
        ],
        "priority": 42,
        "answer": (
            "O ClimaAI **não emite alerta oficial**. Alertas vêm do **INMET** e da "
            "**Defesa Civil**. Aqui você vê uma estimativa educativa de risco na "
            "próxima hora, a partir da simulação."
        ),
    },
    {
        "keywords": [
            "o que é o climaai",
            "oque é o climaai",
            "o que é climaai",
            "quem é você",
            "quem e voce",
            "seu nome",
            "sobre o projeto",
            "o que é o projeto",
            "o que voce faz",
            "o que você faz",
        ],
        "priority": 18,
        "answer": (
            f"Oi! Eu sou a **{ASSISTANT_NAME}** 🌬️ — guia do ClimaAI Ouro Branco.\n\n"
            "O ClimaAI estima o **risco de chuva na próxima hora** em Ouro Branco–MG "
            "com um Random Forest treinado em dados do INMET. Posso explicar o "
            "projeto e também rodar o modelo com os dados da Previsão Guiada quando "
            "você perguntar sobre a próxima hora."
        ),
    },
    {
        "keywords": ["como o modelo", "como funciona", "funcionamento", "pipeline", "fluxo"],
        "priority": 20,
        "answer": (
            "Fluxo de inferência: dados atuais → **imputador** → **scaler** → "
            "**Random Forest** → probabilidade de chuva na próxima hora.\n\n"
            "A ordem das colunas segue `features_chuva.joblib`. Eu uso exatamente "
            "esse pipeline quando você pergunta se chove na próxima hora."
        ),
    },
    {
        "keywords": ["dados", "inmet", "fonte", "dataset", "histórico", "historico"],
        "priority": 15,
        "answer": (
            "Há **três fontes** na interface: (1) medição **atual** da API do "
            "INMET A513, quando disponível; (2) **último registro real** do "
            "dataset local do projeto (histórico, offline/reprodutível); "
            "(3) **simulação manual** para testar cenários. Os dados históricos "
            "incluem precipitação, temperatura, orvalho, umidade, pressão, "
            "radiação, vento, hora e mês. A API atual depende da disponibilidade "
            "pública; o registro local é real, mas não é tempo real."
        ),
    },
    {
        "keywords": ["risco baixo", "significa baixo", "nível baixo", "nivel baixo"],
        "priority": 25,
        "answer": (
            "**Risco baixo** = probabilidade **menor que 20%**. Condições pouco "
            "favoráveis à chuva na próxima hora — ainda assim, acompanhe fontes oficiais."
        ),
    },
    {
        "keywords": ["risco moderado", "significa moderado", "nível moderado", "nivel moderado"],
        "priority": 25,
        "answer": (
            "**Risco moderado** = entre **20% e 50%**. Há sinais de instabilidade. "
            "Não é chuva garantida — é um convite a ficar atento."
        ),
    },
    {
        "keywords": ["risco alto", "significa alto", "nível alto", "nivel alto"],
        "priority": 25,
        "answer": (
            "**Risco alto** = probabilidade **≥ 50%**. Chance relevante de chuva "
            "na próxima hora segundo o modelo — sem substituir alerta oficial."
        ),
    },
    {
        "keywords": [
            "substitui",
            "substitui previsão",
            "substitui a previsão",
            "pode substituir",
            "previsão oficial",
            "previsao oficial",
        ],
        "priority": 36,
        "answer": (
            "Não. O ClimaAI **não substitui** previsão oficial, INMET ou Defesa Civil. "
            "É um projeto acadêmico de Machine Learning para educação e demonstração."
        ),
    },
    {
        "keywords": ["ouro branco", "ajudar a cidade", "ajudar ouro", "município", "municipio"],
        "priority": 18,
        "answer": (
            "Em Ouro Branco, o ClimaAI apoia educação climática, inovação pública e "
            "estudos locais — sempre como complemento, nunca no lugar de alertas oficiais."
        ),
    },
    {
        "keywords": ["defesa civil", "defesa", "emergência", "emergencia"],
        "priority": 34,
        "answer": (
            "A **Defesa Civil** orienta emergências e emite alertas oficiais. "
            "O ClimaAI não faz parte desse sistema. Em risco real, siga as autoridades."
        ),
    },
    {
        "keywords": ["limitação", "limitações", "limitacoes", "limitado", "não faz", "nao faz"],
        "priority": 22,
        "answer": (
            "Limitações: o modelo olha só a **hora atual**; não prevê amanhã/fim de "
            "semana; não usa radar em tempo real; e o resultado depende dos dados "
            "informados. Trate como estimativa probabilística."
        ),
    },
    {
        "keywords": ["interpretar probabilidade", "o que é probabilidade", "o que e probabilidade"],
        "priority": 20,
        "answer": (
            "A probabilidade é a chance estimada de chuva **na próxima hora**. "
            "Faixas: baixo < 20%, moderado 20–50%, alto ≥ 50%. "
            "Pergunte **chove na próxima hora?** para eu calcular com os dados atuais."
        ),
    },
    {
        "keywords": [
            "machine learning",
            "aprendizado de máquina",
            "aprendizado de maquina",
            "inteligência artificial",
            "inteligencia artificial",
            "ml",
        ],
        "priority": 16,
        "answer": (
            "**Machine Learning** aprende padrões em dados históricos. No ClimaAI, "
            "o Random Forest aprendeu a relação entre condições meteorológicas e "
            "chuva na hora seguinte."
        ),
    },
    {
        "keywords": ["random forest", "floresta", "classificador", "árvore", "arvore"],
        "priority": 24,
        "answer": (
            "**Random Forest** combina várias árvores de decisão. No ClimaAI foi o "
            "modelo final (AUC 0,9150). Fluxo: imputador → scaler → floresta."
        ),
    },
]

FALLBACK_ANSWER = (
    "Ainda não tenho uma resposta específica para essa pergunta. "
    "Posso te ajudar explicando o projeto, o modelo, os dados do INMET, "
    "os níveis de risco, as limitações da previsão ou como usar a aba "
    "Previsão Guiada."
)


# ---------------------------------------------------------------------------
# Carregamento e inferência
# ---------------------------------------------------------------------------
def _ensure_sklearn_compat(imputer, scaler):
    """
    Ajuste leve para artefatos salvos em outra versão do scikit-learn.
    Não altera os .joblib em disco — só completa atributos internos ausentes.
    """
    if not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = np.float64
    return imputer, scaler


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Carrega modelo, imputador, scaler e lista de features (cacheados)."""
    missing = [path.name for path in ARTIFACT_PATHS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Arquivos não encontrados em models/: " + ", ".join(missing)
        )

    model = joblib.load(ARTIFACT_PATHS["modelo"])
    imputer = joblib.load(ARTIFACT_PATHS["imputador"])
    scaler = joblib.load(ARTIFACT_PATHS["scaler"])
    features = [str(feature) for feature in joblib.load(ARTIFACT_PATHS["features"])]
    imputer, scaler = _ensure_sklearn_compat(imputer, scaler)

    forbidden = {"precipitacao_proxima_hora_mm", "chuva_proxima_hora"}
    invalid = forbidden.intersection(features)
    if invalid:
        raise ValueError(
            "A lista de features contém variáveis proibidas: " + ", ".join(invalid)
        )

    missing_inputs = set(features) - set(INPUT_FEATURES)
    if missing_inputs:
        raise ValueError(
            "O artefato de features exige entradas não disponíveis: "
            + ", ".join(sorted(missing_inputs))
        )

    return model, imputer, scaler, features


def predict_rain(input_values, artifacts):
    """entrada → ordem de features → imputador → scaler → modelo."""
    model, imputer, scaler, features = artifacts
    # Garante a ordem exata salva em features_chuva.joblib
    ordered_row = {name: input_values[name] for name in features}
    ordered_input = pd.DataFrame([ordered_row], columns=features)
    imputed_input = imputer.transform(ordered_input)
    scaled_input = scaler.transform(imputed_input)
    prediction = int(model.predict(scaled_input)[0])

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("O modelo carregado não possui a classe positiva 1.")
    probability = float(model.predict_proba(scaled_input)[0][classes.index(1)])
    return prediction, probability, features


def risk_details(probability):
    """Classifica o risco: baixo (<20%), moderado (20–50%), alto (≥50%)."""
    if probability < 0.20:
        return (
            "Baixo",
            "risk-low",
            "Condições pouco favoráveis à chuva na próxima hora.",
            "🟢",
        )
    if probability < 0.50:
        return (
            "Moderado",
            "risk-moderate",
            "Há sinais de instabilidade. Acompanhe as condições meteorológicas.",
            "🟡",
        )
    return (
        "Alto",
        "risk-high",
        "As condições indicam chance relevante de chuva na próxima hora.",
        "🔴",
    )


def build_factor_reasons(inputs, max_reasons=4):
    """
    Lista curta de fatores observados nas entradas (máx. 3–4).
    Pressão baixa: limiar ~899 mb (a estação de Ouro Branco opera na
    faixa aproximada de 887 a 911 mb).
    """
    reasons = []

    def _num(chave):
        valor = inputs.get(chave)
        if valor is None:
            return None
        try:
            numero = float(valor)
        except (TypeError, ValueError):
            return None
        if np.isnan(numero):
            return None
        return numero

    umidade = _num("umidade_pct")
    if umidade is not None:
        if umidade >= 85:
            reasons.append("umidade elevada, o que pode favorecer chuva")
        elif 50 <= umidade < 85:
            reasons.append("umidade moderada")
        elif umidade < 50:
            reasons.append("umidade relativamente baixa")

    pressao = _num("pressao_mb")
    if pressao is not None and pressao <= 899:
        reasons.append(
            "pressão atmosférica mais baixa, associada a instabilidade"
        )

    radiacao = _num("radiacao_kj_m2")
    if radiacao is not None:
        if radiacao <= 500:
            reasons.append("radiação solar baixa, o que pode indicar nebulosidade")
        elif radiacao >= 1500:
            reasons.append("radiação solar ainda elevada")

    precipitacao = _num("precipitacao_mm")
    if precipitacao is not None:
        if precipitacao > 0:
            reasons.append(
                "precipitação já registrada no momento, com possível continuidade"
            )
        else:
            reasons.append("baixa precipitação atual")

    temperatura = _num("temperatura_c")
    orvalho = _num("ponto_orvalho_c")
    if temperatura is not None and orvalho is not None:
        if temperatura - orvalho <= 2:
            reasons.append(
                "temperatura próxima do ponto de orvalho (ar mais saturado)"
            )

    mes = _num("mes")
    if mes is not None and int(mes) in {10, 11, 12, 1, 2}:
        reasons.append(
            "mês dentro do período historicamente mais chuvoso da base"
        )

    hora = _num("hora")
    if hora is not None:
        hour = int(hora)
        if hour <= 8 or hour >= 17:
            reasons.append(
                "hora em faixa com maior ocorrência de chuva na análise exploratória"
            )

    if not reasons:
        reasons.append("conjunto das condições meteorológicas informadas")

    return reasons[:max_reasons]


def obter_hora_brasilia():
    """Retorna a hora atual no fuso de Brasília (UTC-3)."""
    fuso_brasilia = timezone(timedelta(hours=-3))
    agora_brasilia = datetime.now(fuso_brasilia)
    return agora_brasilia.hour


def data_brasilia_hoje():
    """Data de hoje no fuso de Brasília."""
    fuso_brasilia = timezone(timedelta(hours=-3))
    return datetime.now(fuso_brasilia).date()


def formatar_janela_previsao(hora):
    """Formata a janela de uma hora. Ex.: 23 → das 23:00 às 00:00."""
    hora_inicio = int(hora)
    hora_fim = (hora_inicio + 1) % 24
    return f"das {hora_inicio:02d}:00 às {hora_fim:02d}:00"


def converter_valor_inmet(valor):
    """Converte valor textual/numérico do INMET para float; None se inválido."""
    if valor is None:
        return None
    if isinstance(valor, (int, float, np.integer, np.floating)):
        numero = float(valor)
        if np.isnan(numero):
            return None
        return numero
    texto = str(valor).strip()
    if not texto or texto.lower() in {"none", "null", "nan", "-"}:
        return None
    texto = texto.replace(",", ".")
    try:
        return float(texto)
    except ValueError:
        return None


def parse_hora_inmet(hr_medicao):
    """Converte HR_MEDICAO do INMET (ex.: '1800', '18', '18:00') para 0–23."""
    if hr_medicao is None:
        return None
    texto = str(hr_medicao).strip()
    if not texto or texto.lower() in {"none", "null", "nan"}:
        return None
    if ":" in texto:
        try:
            return int(texto.split(":")[0]) % 24
        except ValueError:
            return None
    digitos = "".join(ch for ch in texto if ch.isdigit())
    if not digitos:
        return None
    numero = int(digitos)
    if numero > 23:
        numero = numero // 100
    return max(0, min(23, numero))


def _http_get_json(url):
    """GET JSON com User-Agent; tenta SSL padrão e fallback sem verificação."""
    headers = {
        "User-Agent": "ClimaAI-OuroBranco/1.0 (projeto-academico)",
        "Accept": "application/json",
    }
    request = Request(url, headers=headers)

    def _read(context=None):
        with urlopen(request, timeout=35, context=context) as response:
            status = getattr(response, "status", 200)
            raw = response.read()
            if status == 204 or not raw:
                return []
            return json.loads(raw.decode("utf-8"))

    try:
        return _read()
    except ssl.SSLCertVerificationError:
        return _read(context=ssl._create_unverified_context())
    except HTTPError as error:
        if error.code == 204:
            return []
        raise


def _ordenar_registros_inmet(registros):
    """Ordena registros INMET do mais antigo ao mais recente."""
    def chave(registro):
        data = str(registro.get("DT_MEDICAO") or "")
        hora = parse_hora_inmet(registro.get("HR_MEDICAO"))
        hora = 0 if hora is None else hora
        return (data, hora)

    return sorted(registros, key=chave)


def _registro_para_inputs(registro):
    """Converte um registro bruto do INMET para o dicionário do modelo."""
    inputs = {feature: None for feature in INPUT_FEATURES}
    missing = []

    for origem, destino in INMET_FIELD_MAP.items():
        valor = converter_valor_inmet(registro.get(origem))
        inputs[destino] = valor
        if valor is None:
            missing.append(destino)

    hora = parse_hora_inmet(registro.get("HR_MEDICAO"))
    inputs["hora"] = hora
    if hora is None:
        missing.append("hora")

    # Mês a partir da data da medição (YYYY-MM-DD)
    data_txt = str(registro.get("DT_MEDICAO") or "").strip()
    mes = None
    data_label = None
    if data_txt:
        try:
            data_obj = datetime.strptime(data_txt[:10], "%Y-%m-%d")
            mes = data_obj.month
            hora_txt = f"{(hora if hora is not None else 0):02d}:00"
            data_label = f"{data_obj.strftime('%d/%m/%Y')} {hora_txt}"
        except ValueError:
            mes = None
    inputs["mes"] = mes
    if mes is None:
        missing.append("mes")

    if data_label is None and hora is not None:
        data_label = f"hora {hora:02d}:00"

    meta = {
        "dt_medicao": data_txt[:10] if data_txt else None,
        "hr_medicao": registro.get("HR_MEDICAO"),
        "hora": hora,
        "label_datahora": data_label or "data/hora indisponível",
        "missing_fields": missing,
        "estacao": INMET_ESTACAO,
        "fonte": FONTE_REAL,
    }
    return inputs, meta


def buscar_dados_reais_inmet_a513():
    """
    Busca a medição horária mais recente da estação A513 (Ouro Branco-MG).
    Consulta hoje e dias anteriores, pois a última medição pode estar atrasada.
    Retorna dict: {ok, inputs, meta, error}.
    """
    hoje = data_brasilia_hoje()
    # Tenta janelas crescentes: 1, 2 e 7 dias para achar a última medição
    for dias_atras in (1, 2, 7):
        data_inicial = hoje - timedelta(days=dias_atras)
        url = (
            f"{INMET_BASE_URL}/estacao/"
            f"{data_inicial.isoformat()}/{hoje.isoformat()}/{INMET_ESTACAO}"
        )
        try:
            registros = _http_get_json(url)
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError, OSError) as error:
            return {
                "ok": False,
                "inputs": None,
                "meta": None,
                "error": str(error),
            }

        if not registros:
            continue

        ordenados = _ordenar_registros_inmet(registros)
        # Prefere o registro mais recente que tenha pelo menos temperatura ou umidade
        escolhido = None
        for registro in reversed(ordenados):
            tem = converter_valor_inmet(registro.get("TEM_INS"))
            umd = converter_valor_inmet(registro.get("UMD_INS"))
            if tem is not None or umd is not None:
                escolhido = registro
                break
        if escolhido is None:
            escolhido = ordenados[-1]

        inputs, meta = _registro_para_inputs(escolhido)
        return {"ok": True, "inputs": inputs, "meta": meta, "error": None}

    return {
        "ok": False,
        "inputs": None,
        "meta": None,
        "error": "Nenhuma medição recente encontrada para a estação A513.",
    }


def clamp_feature_value(feature, value):
    """Ajusta valor aos limites do formulário."""
    lo, hi = FIELD_LIMITS[feature]
    if feature in {"hora", "mes"}:
        return int(np.clip(int(round(float(value))), lo, hi))
    return float(np.clip(float(value), lo, hi))


def ensure_pg_fields():
    """Garante que os campos da Previsão Guiada existam no session_state."""
    if st.session_state.get("pg_fields_ready"):
        return
    for feature, valor in SCENARIOS["Personalizado"].items():
        st.session_state[f"pg_{feature}"] = valor
    st.session_state["pg_fields_ready"] = True


def apply_values_to_pg_fields(values):
    """Grava valores nos widgets da Previsão Guiada; retorna features ausentes."""
    ensure_pg_fields()
    missing = []
    defaults = SCENARIOS["Personalizado"]
    for feature in INPUT_FEATURES:
        bruto = None if values is None else values.get(feature)
        if bruto is None or (isinstance(bruto, float) and np.isnan(bruto)):
            missing.append(feature)
            if f"pg_{feature}" not in st.session_state:
                st.session_state[f"pg_{feature}"] = defaults[feature]
            continue
        st.session_state[f"pg_{feature}"] = clamp_feature_value(feature, bruto)
    return missing


@st.cache_data(show_spinner=False)
def carregar_ultimo_registro_real_local():
    """
    Carrega o registro mais recente do dataset local processado.
    Retorna dict: {ok, inputs, meta, error}.
    """
    if not LOCAL_DATASET_PATH.is_file():
        return {
            "ok": False,
            "inputs": None,
            "meta": None,
            "error": f"Arquivo não encontrado: {LOCAL_DATASET_PATH.name}",
        }

    try:
        dataframe = pd.read_csv(LOCAL_DATASET_PATH)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        return {
            "ok": False,
            "inputs": None,
            "meta": None,
            "error": str(error),
        }

    if "data_hora" not in dataframe.columns:
        return {
            "ok": False,
            "inputs": None,
            "meta": None,
            "error": "Coluna data_hora ausente no dataset local.",
        }

    dataframe = dataframe.copy()
    dataframe["data_hora"] = pd.to_datetime(dataframe["data_hora"], errors="coerce")
    dataframe = dataframe.dropna(subset=["data_hora"])

    # Exige o mínimo de variáveis meteorológicas para um registro utilizável
    obrigatorias = [
        "temperatura_c",
        "umidade_pct",
        "pressao_mb",
        "hora",
        "mes",
    ]
    existentes = [col for col in obrigatorias if col in dataframe.columns]
    if len(existentes) < len(obrigatorias):
        return {
            "ok": False,
            "inputs": None,
            "meta": None,
            "error": "Dataset local sem colunas suficientes para o modelo.",
        }

    dataframe = dataframe.dropna(subset=existentes)
    if dataframe.empty:
        return {
            "ok": False,
            "inputs": None,
            "meta": None,
            "error": "Nenhum registro válido encontrado no dataset local.",
        }

    dataframe = dataframe.sort_values("data_hora")
    linha = dataframe.iloc[-1]

    inputs = {}
    missing = []
    for feature in INPUT_FEATURES:
        if feature not in linha.index:
            inputs[feature] = None
            missing.append(feature)
            continue
        valor = linha[feature]
        if pd.isna(valor):
            inputs[feature] = None
            missing.append(feature)
        else:
            inputs[feature] = float(valor) if feature not in {"hora", "mes"} else int(valor)

    data_hora = linha["data_hora"]
    label = data_hora.strftime("%d/%m/%Y %H:00")
    meta = {
        "fonte": FONTE_LOCAL,
        "label_datahora": label,
        "data_hora": data_hora.isoformat(sep=" "),
        "hora": inputs.get("hora"),
        "missing_fields": missing,
        "estacao": INMET_ESTACAO,
        "observacao": (
            "Registro histórico real da estação INMET A513 presente "
            "no dataset do projeto."
        ),
    }
    return {"ok": True, "inputs": inputs, "meta": meta, "error": None}


def aplicar_fonte_local():
    """Carrega o último registro local e aplica nos campos da interface."""
    resultado = carregar_ultimo_registro_real_local()
    if not resultado["ok"]:
        st.session_state["local_ok"] = False
        st.session_state["local_error"] = resultado.get("error")
        st.session_state["local_meta"] = None
        return False

    missing = apply_values_to_pg_fields(resultado["inputs"])
    meta = dict(resultado["meta"])
    meta["missing_fields"] = missing or meta.get("missing_fields", [])
    st.session_state["local_meta"] = meta
    st.session_state["local_ok"] = True
    st.session_state["local_error"] = None
    st.session_state["current_inputs"] = {
        feature: st.session_state[f"pg_{feature}"] for feature in INPUT_FEATURES
    }
    return True


def fonte_atual():
    """Retorna a fonte de dados selecionada na sidebar."""
    return st.session_state.get("fonte_dados", FONTE_REAL)


def fonte_atual_eh_real():
    """True quando a fonte é a medição atual da API INMET A513."""
    return fonte_atual() == FONTE_REAL


def fonte_atual_eh_local():
    """True quando a fonte é o último registro do dataset local."""
    return fonte_atual() == FONTE_LOCAL


def fonte_usa_hora_do_registro():
    """True quando a hora vem da medição/registro (não do computador)."""
    return fonte_atual_eh_real() or fonte_atual_eh_local()


def join_reasons(reasons):
    """Junta motivos em frase natural em português."""
    if len(reasons) == 1:
        return reasons[0]
    if len(reasons) == 2:
        return f"{reasons[0]} e {reasons[1]}"
    return ", ".join(reasons[:-1]) + f" e {reasons[-1]}"


def build_auto_explanation(inputs, risk_label):
    """Explicação usada no card da Previsão Guiada."""
    reasons = build_factor_reasons(inputs, max_reasons=4)
    return (
        f"Com base nas condições informadas, o modelo identificou risco "
        f"{risk_label.lower()} porque {join_reasons(reasons)}."
    )


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _keyword_match(keyword: str, text: str) -> bool:
    text_n = _normalize_text(text)
    key_n = _normalize_text(keyword)
    if len(key_n) <= 3:
        return re.search(rf"\b{re.escape(key_n)}\b", text_n) is not None
    return key_n in text_n


def _matches_any(keywords, text: str) -> bool:
    return any(_keyword_match(kw, text) for kw in keywords)


def is_future_weather_question(text: str) -> bool:
    """Amanhã / fim de semana / previsão geral — sem usar o modelo."""
    return _matches_any(FUTURE_WEATHER_KEYWORDS, text)


def is_next_hour_question(text: str) -> bool:
    """
    Perguntas sobre risco/chance de chuva — usar o modelo.
    Perguntas genéricas ("vai chover?", "chove?") também contam,
    desde que não citem horizonte futuro (amanhã, fim de semana...).
    """
    if is_future_weather_question(text):
        return False
    if _matches_any(NEXT_HOUR_KEYWORDS, text):
        return True
    if _matches_any(GENERIC_RAIN_KEYWORDS, text):
        return True

    text_n = _normalize_text(text)

    # Pergunta muito curta só com o verbo: "chove?", "chove agora?"
    stripped = text_n.strip(" ?!.")
    if stripped in ("chove", "chovera", "choverá", "vai chover", "chovendo"):
        return True

    # Combinações soltas: risco/chance/probabilidade + chuva/chover
    rain_terms = ("chuva", "chover", "chove")
    intent_terms = ("risco", "chance", "probabilidade", "possibilidade")
    if any(r in text_n for r in rain_terms) and any(i in text_n for i in intent_terms):
        return True

    # Menção a chuva junto com referência aos dados atuais
    has_horizon = any(
        h in text_n
        for h in ("proxima hora", "agora", "nesses dados", "esses dados", "dados atuais")
    )
    if has_horizon and any(r in text_n for r in rain_terms):
        return True

    return False


def get_current_inputs_for_model():
    """Dados atuais da Previsão Guiada (session_state) ou cenário padrão."""
    if all(f"pg_{feature}" in st.session_state for feature in INPUT_FEATURES):
        inputs = {
            feature: st.session_state[f"pg_{feature}"]
            for feature in INPUT_FEATURES
        }
        # Campos ausentes (API ou CSV) vão como NaN para o imputador do pipeline
        if fonte_atual_eh_real():
            meta_miss = (st.session_state.get("inmet_meta") or {}).get(
                "missing_fields", []
            )
        elif fonte_atual_eh_local():
            meta_miss = (st.session_state.get("local_meta") or {}).get(
                "missing_fields", []
            )
        else:
            meta_miss = []
        for feature in meta_miss:
            inputs[feature] = np.nan
        return inputs
    if "current_inputs" in st.session_state and st.session_state["current_inputs"]:
        return dict(st.session_state["current_inputs"])
    if "last_inputs" in st.session_state and st.session_state["last_inputs"]:
        return dict(st.session_state["last_inputs"])
    scenario_name = st.session_state.get("selected_scenario", "Personalizado")
    return dict(SCENARIOS.get(scenario_name, SCENARIOS["Personalizado"]))


def _formatar_datahora_brisa(label_datahora: str) -> str:
    """Converte 'DD/MM/AAAA HH:00' em 'DD/MM/AAAA às HH:00'."""
    partes = str(label_datahora or "").strip().split(" ")
    if len(partes) == 2:
        return f"{partes[0]} às {partes[1]}"
    return label_datahora or "data indisponível"


def brisa_model_reply(artifacts):
    """
    Roda o modelo com os dados da Previsão Guiada.
    Em modo INMET atual ou registro local: usa a hora do registro.
    Em simulação: usa horário de Brasília (padrão) ou a hora dos campos.
    """
    if artifacts is None:
        return (
            "Ainda não consigo consultar o modelo porque os artefatos em "
            "`models/` não estão disponíveis. Exporte os quatro arquivos .joblib "
            "pelo notebook e recarregue a página. Enquanto isso, posso explicar "
            "o projeto e como usar a Previsão Guiada."
        )

    inputs = get_current_inputs_for_model()

    if fonte_atual_eh_real():
        meta = st.session_state.get("inmet_meta") or {}
        if not st.session_state.get("inmet_ok"):
            return (
                "Ainda não consegui obter a medição atual do INMET A513. "
                "Na Previsão Guiada, clique em **Atualizar dados reais do INMET**, "
                "use o **último registro real do dataset local** ou "
                "a **Simulação manual**."
            )
        hora_usada = int(inputs.get("hora", 0))
        intro = (
            "Busquei os dados mais recentes da estação automática INMET A513 "
            "de Ouro Branco-MG. "
            f"A última medição disponível é de "
            f"**{_formatar_datahora_brisa(meta.get('label_datahora', ''))}**. "
        )
    elif fonte_atual_eh_local():
        meta = st.session_state.get("local_meta") or {}
        if not st.session_state.get("local_ok"):
            return (
                "Ainda não consegui carregar o último registro real do dataset "
                "local. Verifique se o arquivo processado existe em "
                "`data/processed/` ou use a **Simulação manual**."
            )
        hora_usada = int(inputs.get("hora", 0))
        intro = (
            "Usei o último registro real disponível no dataset local do projeto, "
            "coletado da estação INMET A513 de Ouro Branco-MG. "
            "Esse registro é histórico, não uma medição em tempo real. "
            f"A data/hora do registro é "
            f"**{_formatar_datahora_brisa(meta.get('label_datahora', ''))}**. "
        )
    else:
        if st.session_state.get("usar_hora_brasilia", True):
            hora_usada = obter_hora_brasilia()
            inputs["hora"] = hora_usada
            intro = (
                "Usei os valores informados na aba Previsão Guiada e considerei "
                "o horário atual de Brasília. "
            )
        else:
            hora_usada = int(inputs.get("hora", 0))
            intro = (
                "Usei os valores informados na aba Previsão Guiada "
                "(modo simulação com hora manual). "
            )

    try:
        _prediction, probability, _features = predict_rain(inputs, artifacts)
    except (ValueError, TypeError, AttributeError) as error:
        return (
            f"Tentei usar o modelo com os dados disponíveis, mas ocorreu "
            f"um problema: {error}. Verifique os valores e tente de novo."
        )

    risk, _, _, _ = risk_details(probability)
    reasons = build_factor_reasons(inputs, max_reasons=4)
    pct = f"{probability * 100:.2f}".replace(".", ",")
    janela = formatar_janela_previsao(hora_usada)

    return (
        f"{intro}"
        f"A janela analisada é **{janela}**. "
        f"O modelo estima **{pct}%** de chance de chuva nesse intervalo, "
        f"indicando **risco {risk.lower()}**. "
        f"Os principais fatores observados foram {join_reasons(reasons)}. "
        f"Essa é uma estimativa acadêmica baseada no modelo treinado, "
        f"não uma previsão meteorológica oficial."
    )


def assistant_reply(question: str, artifacts=None) -> str:
    """
    Ordem de decisão:
    1) horizonte futuro → resposta fixa (sem modelo)
    2) próxima hora → roda o Random Forest
    3) conhecimento por palavras-chave
    4) fallback amigável
    """
    text = question.lower().strip()
    if not text:
        return (
            f"Oi! Eu sou a {ASSISTANT_NAME}. Pergunte **chove na próxima hora?** "
            "para eu usar o modelo, ou peça explicações sobre o projeto, riscos e limitações."
        )

    if is_future_weather_question(text):
        return FUTURE_WEATHER_ANSWER

    if is_next_hour_question(text):
        return brisa_model_reply(artifacts)

    best = None
    best_score = 0
    for item in ASSISTANT_KNOWLEDGE:
        matched = [kw for kw in item["keywords"] if _keyword_match(kw, text)]
        if not matched:
            continue
        length_bonus = max(len(_normalize_text(kw)) for kw in matched) // 2
        score = len(matched) * 12 + item["priority"] + length_bonus
        if score > best_score:
            best_score = score
            best = item["answer"]

    return best if best else FALLBACK_ANSWER


def format_chat_html(text: str) -> str:
    """Escapa HTML e preserva quebras de linha / negrito simples (**texto**)."""
    safe = escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    return safe.replace("\n", "<br>")


# ---------------------------------------------------------------------------
# CSS — contraste forte + identidade teal/azul
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --text-main: #0f172a;
            --text-secondary: #475569;
            --teal: #0f766e;
            --blue: #0284c7;
            --bg: #f8fafc;
        }

        .stApp {
            background:
                radial-gradient(circle at 90% 0%, rgba(15, 118, 110, .10), transparent 28rem),
                radial-gradient(circle at 8% 12%, rgba(2, 132, 199, .08), transparent 22rem),
                linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
            color: #0f172a;
        }

        /* Texto padrão do app (fundos claros): sempre escuro */
        .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li,
        .stMarkdown span, .stMarkdown strong,
        label, .stCaption, [data-testid="stWidgetLabel"] p {
            color: #0f172a !important;
        }
        .stCaption, .stCaption p,
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #475569 !important;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #0f172a !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span {
            color: #0f172a !important;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
            color: #0f172a !important;
        }

        /* Sidebar escura: texto claro só aqui */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #0f3f4c 55%, #0f766e 140%);
        }
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] .stMarkdown li,
        [data-testid="stSidebar"] .stMarkdown span,
        [data-testid="stSidebar"] .stMarkdown strong,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #f8fafc !important;
        }
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] .stCaption p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #cbd5e1 !important;
        }
        [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
            color: #0f172a !important;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(248, 250, 252, .25) !important;
        }

        /* Navegação principal: st.radio horizontal com visual de menu */
        [data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-direction: row;
            flex-wrap: wrap;
            gap: .45rem;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: .4rem .5rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, .07);
            margin-bottom: 1rem;
        }
        [data-testid="stRadio"] label {
            border-radius: 11px;
            padding: .55rem 1.1rem !important;
            margin: 0 !important;
            cursor: pointer;
            background: transparent;
            transition: background .15s ease;
        }
        /* Esconde o círculo do radio: só o texto vira o botão */
        [data-testid="stRadio"] label > div:first-child {
            display: none;
        }
        [data-testid="stRadio"] label p {
            color: #0f172a !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            opacity: 1 !important;
        }
        [data-testid="stRadio"] label:hover {
            background: #f0fdfa;
        }
        [data-testid="stRadio"] label:hover p {
            color: #0f766e !important;
        }
        [data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(135deg, #0284c7 0%, #0f766e 100%);
            box-shadow: 0 6px 14px rgba(15, 118, 110, .25);
        }
        [data-testid="stRadio"] label:has(input:checked) p {
            color: #ffffff !important;
        }

        .hero {
            padding: 2.1rem 2.2rem;
            border-radius: 26px;
            color: #ffffff;
            background: linear-gradient(125deg, #0f172a 0%, #0f4c5c 48%, #0f766e 100%);
            box-shadow: 0 18px 40px rgba(15, 23, 42, .18);
            margin-bottom: 1.35rem;
            position: relative;
            overflow: hidden;
        }
        .hero, .hero h1, .hero p, .hero .badge { color: #ffffff !important; }
        .hero::after {
            content: "";
            position: absolute;
            right: -4rem; top: -3rem;
            width: 16rem; height: 16rem;
            border-radius: 50%;
            background: rgba(255,255,255,.08);
        }
        .hero .badge {
            display: inline-block;
            background: rgba(255,255,255,.16);
            border: 1px solid rgba(255,255,255,.22);
            border-radius: 999px;
            padding: .28rem .75rem;
            font-size: .78rem;
            letter-spacing: .04em;
            margin-bottom: .85rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.55rem;
            letter-spacing: -.03em;
            font-weight: 750;
            position: relative;
            z-index: 1;
        }
        .hero p {
            margin: .55rem 0 0;
            font-size: 1.12rem;
            opacity: .95;
            max-width: 42rem;
            position: relative;
            z-index: 1;
        }

        .section-card, .metric-card, .info-card, .chat-user, .chat-bot {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 8px 26px rgba(15, 23, 42, .06);
        }
        .metric-card { text-align: center; min-height: 118px; }
        .metric-card .icon { font-size: 1.35rem; margin-bottom: .25rem; }
        .metric-card .value {
            color: #0f766e !important;
            font-size: 1.55rem;
            font-weight: 750;
            line-height: 1.2;
        }
        .metric-card .label {
            color: #475569 !important;
            font-size: .88rem;
            margin-top: .2rem;
        }

        .info-card h3 {
            margin: 0 0 .45rem;
            color: #0f172a !important;
            font-size: 1.05rem;
        }
        .info-card p {
            margin: 0;
            color: #475569 !important;
            font-size: .95rem;
            line-height: 1.45;
        }

        .block-title {
            color: #0f172a !important;
            font-weight: 700;
            font-size: 1.02rem;
            margin: .2rem 0 .75rem;
            padding-left: .55rem;
            border-left: 4px solid #0f766e;
        }

        /* Card "Condições atuais enviadas ao modelo" */
        .current-data-card {
            background: #f0f9ff;
            border: 1px solid #bae6fd;
            border-radius: 18px;
            padding: 1.15rem 1.3rem 1.25rem;
            box-shadow: 0 8px 26px rgba(15, 23, 42, .05);
            margin: 1rem 0 .85rem;
        }
        .current-data-card h4 {
            margin: 0 0 .35rem;
            color: #0f172a !important;
            font-size: 1.05rem;
        }
        .current-data-card .desc {
            color: #475569 !important;
            font-size: .92rem;
            line-height: 1.45;
            margin-bottom: .85rem;
        }
        .current-data-card .chips {
            display: flex;
            flex-wrap: wrap;
            gap: .5rem;
        }
        .current-data-card .chip {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: .45rem .75rem;
            font-size: .88rem;
            color: #475569 !important;
        }
        .current-data-card .chip strong {
            color: #0f172a !important;
            font-weight: 700;
        }

        .result-card {
            padding: 1.7rem 1.85rem;
            border-radius: 22px;
            color: #0f172a !important;
            margin: 1rem auto;
            max-width: 820px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, .10);
            text-align: center;
        }
        .result-card, .result-card h2, .result-card p, .result-card .eyebrow {
            color: #0f172a !important;
        }
        .result-card .eyebrow {
            font-size: .82rem;
            letter-spacing: .06em;
            text-transform: uppercase;
            opacity: .9;
            margin-bottom: .35rem;
        }
        .result-card h2 {
            margin: 0 0 .35rem;
            font-size: 2.2rem;
        }
        .result-card p { margin: .35rem 0; line-height: 1.45; }
        .result-card .explain {
            margin-top: .85rem;
            padding-top: .85rem;
            border-top: 1px solid rgba(15, 23, 42, .12);
            font-size: .98rem;
            text-align: left;
            color: #0f172a !important;
        }

        .risk-low {
            background: linear-gradient(135deg, #dcfce7, #f0fdf4);
            border-left: 8px solid #16a34a;
        }
        .risk-moderate {
            background: linear-gradient(135deg, #fef3c7, #fffbeb);
            border-left: 8px solid #d97706;
        }
        .risk-high {
            background: linear-gradient(135deg, #fee2e2, #fff1f2);
            border-left: 8px solid #dc2626;
        }

        .status-ok, .status-warning {
            border-radius: 12px;
            padding: .7rem .85rem;
            margin: .5rem 0 1rem;
            font-size: .9rem;
            color: #f8fafc !important;
        }
        .status-ok { background: rgba(22, 163, 74, .35); }
        .status-warning { background: rgba(245, 158, 11, .35); }

        .chat-user {
            background: linear-gradient(135deg, #e0f2fe, #f0f9ff);
            border-left: 5px solid #0284c7;
            margin: .55rem 0 .55rem 2.5rem;
        }
        .chat-bot {
            background: linear-gradient(135deg, #ecfdf5, #f0fdfa);
            border-left: 5px solid #0f766e;
            margin: .55rem 2.5rem .55rem 0;
        }
        .chat-role {
            font-size: .75rem;
            font-weight: 700;
            letter-spacing: .04em;
            text-transform: uppercase;
            color: #475569 !important;
            margin-bottom: .3rem;
        }
        .chat-text {
            color: #0f172a !important;
            font-size: .98rem;
            line-height: 1.55;
        }
        .chat-panel {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 20px;
            padding: 1.1rem 1.2rem 1.25rem;
            box-shadow: 0 8px 26px rgba(15, 23, 42, .06);
            margin-bottom: .85rem;
        }

        .soft-divider {
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(15, 118, 110, .35), transparent);
            margin: 1.1rem 0 1.3rem;
        }

        /* Inputs claros e legíveis */
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #0f172a !important;
            border-radius: 10px !important;
        }
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            border: 1.5px solid #cbd5e1 !important;
            caret-color: #0f766e !important;
        }
        [data-testid="stTextInput"] input::placeholder {
            color: #64748b !important;
            opacity: 1 !important;
        }
        [data-testid="stWidgetLabel"] label p {
            color: #0f172a !important;
            font-weight: 600 !important;
        }

        /* Botões teal (não vermelho) */
        div.stButton > button,
        div[data-testid="stForm"] button {
            border-radius: 12px;
            min-height: 2.9rem;
            font-weight: 700;
        }
        div.stButton > button[kind="primary"],
        div[data-testid="stForm"] button[kind="primary"],
        button[kind="primary"] {
            background: linear-gradient(135deg, #0284c7 0%, #0f766e 100%) !important;
            border: none !important;
            color: #ffffff !important;
            box-shadow: 0 8px 18px rgba(15, 118, 110, .22) !important;
        }
        div.stButton > button[kind="secondary"],
        button[kind="secondary"] {
            background: #ffffff !important;
            color: #0f172a !important;
            border: 1.5px solid #cbd5e1 !important;
        }

        /* Alertas / info com texto escuro */
        [data-testid="stAlert"] {
            color: #0f172a !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Carregar artefatos
# ---------------------------------------------------------------------------
try:
    artifacts = load_artifacts()
    artifact_error = None
except (FileNotFoundError, ValueError, OSError, ImportError) as error:
    artifacts = None
    artifact_error = str(error)

# Histórico do assistente
if (
    "chat_history" not in st.session_state
    or st.session_state.get("assistant_persona") != ASSISTANT_NAME
):
    st.session_state["assistant_persona"] = ASSISTANT_NAME
    st.session_state["chat_history"] = [
        {
            "role": "assistant",
            "content": (
                f"Olá! Eu sou a {ASSISTANT_NAME} 🌬️\n\n"
                "Posso explicar o projeto e também **usar o modelo treinado** "
                "quando você perguntar algo como **vai chover?**\n\n"
                "Posso usar a medição atual do INMET A513, o último registro "
                "real do dataset local ou a simulação manual. "
                "Para amanhã ou fim de semana, eu não invento previsão — "
                "aí indico INMET e Defesa Civil. O que você gostaria de saber?"
            ),
        }
    ]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
ensure_pg_fields()

# Migra valor antigo do seletor, se existir em sessão anterior
if st.session_state.get("fonte_dados") not in FONTES_DISPONIVEIS:
    st.session_state["fonte_dados"] = FONTE_REAL

with st.sidebar:
    st.markdown("## 🌦️ ClimaAI")
    st.caption("Inteligência meteorológica para Ouro Branco–MG")
    st.markdown("---")

    st.markdown("### Fonte dos dados para previsão")
    fonte_dados = st.radio(
        "Fonte dos dados para previsão",
        FONTES_DISPONIVEIS,
        index=0,
        key="fonte_dados",
        label_visibility="collapsed",
    )
    modo_real = fonte_dados == FONTE_REAL
    modo_local = fonte_dados == FONTE_LOCAL

    # Detecta troca de fonte para carregar dados automaticamente
    if st.session_state.get("_prev_fonte") != fonte_dados:
        if modo_real:
            st.session_state["inmet_force_refresh"] = True
        elif modo_local:
            st.session_state["local_force_load"] = True
        st.session_state["_prev_fonte"] = fonte_dados

    if modo_real:
        st.caption(
            "Usa a medição horária mais recente da estação automática "
            "INMET A513 (Ouro Branco-MG), quando a API pública estiver disponível."
        )
        if st.button(
            "Atualizar dados reais do INMET",
            use_container_width=True,
            key="btn_refresh_inmet",
        ):
            st.session_state["inmet_force_refresh"] = True

        precisa_buscar = st.session_state.pop("inmet_force_refresh", False)
        if precisa_buscar:
            with st.spinner("Consultando estação INMET A513..."):
                resultado = buscar_dados_reais_inmet_a513()
            if resultado["ok"]:
                missing = apply_values_to_pg_fields(resultado["inputs"])
                meta = dict(resultado["meta"])
                meta["missing_fields"] = missing or meta.get("missing_fields", [])
                st.session_state["inmet_meta"] = meta
                st.session_state["inmet_ok"] = True
                st.session_state["inmet_error"] = None
                st.session_state["current_inputs"] = {
                    feature: st.session_state[f"pg_{feature}"]
                    for feature in INPUT_FEATURES
                }
                st.success(
                    f"Dados atualizados: {meta.get('label_datahora', 'ok')}"
                )
            else:
                st.session_state["inmet_ok"] = False
                st.session_state["inmet_error"] = resultado.get("error")
                st.warning(
                    "Não foi possível acessar a medição atual do INMET neste momento."
                )
                st.info(
                    "Você pode tentar novamente, usar o último registro real "
                    "do dataset local ou usar a simulação manual."
                )
        elif st.session_state.get("inmet_ok") and st.session_state.get("inmet_meta"):
            st.caption(
                "Última medição: "
                + st.session_state["inmet_meta"].get("label_datahora", "—")
            )
        elif st.session_state.get("inmet_error"):
            st.warning(
                "Não foi possível acessar a medição atual do INMET neste momento."
            )
            st.info(
                "Você pode tentar novamente, usar o último registro real "
                "do dataset local ou usar a simulação manual."
            )

        if not st.session_state.get("inmet_ok"):
            if st.button(
                "Usar último registro local como fallback",
                use_container_width=True,
                key="btn_fallback_local",
            ):
                st.session_state["fonte_dados"] = FONTE_LOCAL
                st.session_state["local_force_load"] = True
                st.rerun()

    elif modo_local:
        st.caption(
            "Usa o registro mais recente do dataset histórico local "
            "(estação INMET A513). É um dado real, mas não em tempo real."
        )
        if st.button(
            "Recarregar registro local",
            use_container_width=True,
            key="btn_reload_local",
        ):
            st.session_state["local_force_load"] = True

        precisa_local = st.session_state.pop("local_force_load", False)
        if precisa_local or not st.session_state.get("local_ok"):
            with st.spinner("Carregando último registro do dataset local..."):
                ok_local = aplicar_fonte_local()
            if ok_local:
                meta_local = st.session_state.get("local_meta") or {}
                st.success(
                    "Registro local carregado: "
                    + meta_local.get("label_datahora", "ok")
                )
            else:
                st.error(
                    "Não foi possível carregar o dataset local. "
                    + str(st.session_state.get("local_error") or "")
                )
        elif st.session_state.get("local_ok") and st.session_state.get("local_meta"):
            st.caption(
                "Registro: "
                + st.session_state["local_meta"].get("label_datahora", "—")
            )

    else:
        st.markdown("### Cenário rápido para a Previsão Guiada")
        selected_scenario = st.selectbox(
            "Atalho para preencher os campos",
            options=list(SCENARIOS),
            help="O cenário apenas preenche os campos da Previsão Guiada. "
            "Você pode alterar qualquer valor depois.",
            key="selected_scenario",
        )
        if st.session_state.get("_last_scenario_applied") != selected_scenario:
            apply_values_to_pg_fields(SCENARIOS[selected_scenario])
            st.session_state["_last_scenario_applied"] = selected_scenario
            st.session_state["current_inputs"] = {
                feature: st.session_state[f"pg_{feature}"]
                for feature in INPUT_FEATURES
            }
        st.caption(
            "Escolha um cenário para preencher automaticamente os campos da "
            "Previsão Guiada. Depois, você pode alterar qualquer valor manualmente."
        )
        st.caption(
            "Os cenários são apenas exemplos ilustrativos para simulação e não "
            "representam previsão meteorológica em tempo real."
        )

    st.markdown("---")
    st.markdown("### Status do modelo")
    if artifacts:
        st.markdown(
            '<div class="status-ok">● Artefatos carregados e prontos</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-warning">● Artefatos ainda não disponíveis</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Projeto")
    st.markdown(
        """
        **Modelo:** Random Forest Classifier  
        **Horizonte:** próxima hora  
        **Local:** Ouro Branco, Minas Gerais  
        **Estação:** INMET A513  
        **AUC:** 0,9150
        """
    )
    st.caption(
        "Projeto acadêmico. Consulte sempre fontes meteorológicas oficiais."
    )

# Compatibilidade: cenário atual (simulação) ou Personalizado
selected_scenario = st.session_state.get("selected_scenario", "Personalizado")
scenario = SCENARIOS[selected_scenario]


# ---------------------------------------------------------------------------
# Páginas (renderizadas pela navegação st.radio no fim do arquivo)
# ---------------------------------------------------------------------------
def renderizar_inicio():
    """Página inicial: cards de destaque e guia rápido."""
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("📍", "Ouro Branco-MG", "Local"),
        ("📡", "INMET", "Fonte dos dados"),
        ("🌲", "Random Forest", "Modelo final"),
        ("📈", "0.9150", "AUC"),
    ]
    for col, (icon, value, label) in zip((c1, c2, c3, c4), cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="icon">{icon}</div>
                    <div class="value">{value}</div>
                    <div class="label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)

    st.markdown("### Para que serve?")
    st.write(
        "O ClimaAI recebe medições meteorológicas do momento — chuva, temperatura, "
        "umidade, pressão, radiação e vento — e estima a chance de chover na "
        "**próxima hora** em Ouro Branco. A ideia é aproximar ciência de dados e "
        "clima local de forma clara, responsável e útil para educação, demonstração "
        "e estudos. Não substitui alertas oficiais."
    )

    tip1, tip2, tip3 = st.columns(3)
    with tip1:
        st.markdown(
            """
            <div class="info-card">
                <h3>1 · Escolha um cenário</h3>
                <p>Use o menu lateral para carregar um exemplo pronto (dia seco,
                tempo úmido, instabilidade forte…).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tip2:
        st.markdown(
            """
            <div class="info-card">
                <h3>2 · Ajuste e preveja</h3>
                <p>Na aba Previsão Guiada, refine os valores e calcule o risco
                com probabilidade e interpretação.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tip3:
        st.markdown(
            """
            <div class="info-card">
                <h3>3 · Converse com a Brisa</h3>
                <p>Pergunte “chove na próxima hora?” — ela usa o modelo e os
                dados da Previsão Guiada para responder.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

def renderizar_previsao_guiada():
    """Página de previsão: campos, card-resumo, botão e resultado."""
    ensure_pg_fields()
    modo_real = fonte_atual_eh_real()
    modo_local = fonte_atual_eh_local()
    meta_inmet = st.session_state.get("inmet_meta") or {}
    meta_local = st.session_state.get("local_meta") or {}
    campos_bloqueados = (
        (modo_real and st.session_state.get("inmet_ok"))
        or (modo_local and st.session_state.get("local_ok"))
    )

    st.markdown("### Previsão Guiada")
    st.write(
        "A Previsão Guiada estima o risco de chuva na próxima hora a partir "
        "das condições meteorológicas. Você pode usar a medição atual do INMET, "
        "o último registro real do dataset local ou a simulação manual."
    )

    # Card de fonte no topo
    if modo_real and st.session_state.get("inmet_ok"):
        st.markdown(
            f"""
            <div class="current-data-card">
                <h4>📡 Fonte: Dados reais atuais do INMET A513</h4>
                <div class="desc">Origem: estação INMET A513 — Ouro Branco-MG<br>
                Última atualização:
                <strong>{escape(str(meta_inmet.get('label_datahora', '—')))}</strong><br>
                Os campos abaixo foram preenchidos com a última medição disponível
                na API pública.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if meta_inmet.get("missing_fields"):
            st.warning(
                "Alguns dados vieram ausentes na estação e serão tratados "
                "pelo imputador do modelo."
            )
    elif modo_real:
        st.markdown(
            """
            <div class="current-data-card">
                <h4>📡 Fonte: Dados reais atuais do INMET A513</h4>
                <div class="desc">Ainda sem medição atual carregada. Use
                <strong>Atualizar dados reais do INMET</strong> na barra lateral
                ou o fallback para o registro local.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.session_state.get("inmet_error"):
            st.warning(
                "Não foi possível acessar a medição atual do INMET neste momento."
            )
            st.info(
                "Você pode tentar novamente, usar o último registro real "
                "do dataset local ou usar a simulação manual."
            )
            if st.button(
                "Usar último registro local como fallback",
                key="btn_fallback_local_page",
            ):
                st.session_state["fonte_dados"] = FONTE_LOCAL
                st.session_state["local_force_load"] = True
                st.rerun()
    elif modo_local and st.session_state.get("local_ok"):
        st.markdown(
            f"""
            <div class="current-data-card">
                <h4>📁 Fonte: Último registro real do dataset local</h4>
                <div class="desc">Origem: estação INMET A513 — Ouro Branco-MG<br>
                Data/hora do registro:
                <strong>{escape(str(meta_local.get('label_datahora', '—')))}</strong><br>
                Este registro é real e faz parte da base histórica do projeto,
                mas não representa a medição atual em tempo real.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if meta_local.get("missing_fields"):
            st.info(
                "Alguns campos estavam ausentes nesse registro histórico e "
                "serão tratados pelo imputador do modelo."
            )
    elif modo_local:
        st.markdown(
            """
            <div class="current-data-card">
                <h4>📁 Fonte: Último registro real do dataset local</h4>
                <div class="desc">Aguardando o carregamento do dataset local
                processado do projeto.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.session_state.get("local_error"):
            st.error(
                "Não foi possível carregar o registro local. "
                + str(st.session_state.get("local_error"))
            )
    else:
        st.markdown(
            """
            <div class="current-data-card">
                <h4>🧪 Fonte: Simulação manual</h4>
                <div class="desc">Os campos abaixo podem ser ajustados para testar
                cenários meteorológicos. Isso não representa medição em tempo real.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="block-title">Chuva e Temperatura</div>',
        unsafe_allow_html=True,
    )
    col_a1, col_a2, col_a3 = st.columns(3)
    with col_a1:
        precipitation = st.number_input(
            "Precipitação atual (mm)",
            min_value=FIELD_LIMITS["precipitacao_mm"][0],
            max_value=FIELD_LIMITS["precipitacao_mm"][1],
            step=0.1,
            key="pg_precipitacao_mm",
            disabled=campos_bloqueados,
            help="Chuva registrada no momento da medição (mm).",
        )
    with col_a2:
        temperature = st.number_input(
            "Temperatura (°C)",
            min_value=FIELD_LIMITS["temperatura_c"][0],
            max_value=FIELD_LIMITS["temperatura_c"][1],
            step=0.1,
            key="pg_temperatura_c",
            disabled=campos_bloqueados,
            help="Temperatura do ar em graus Celsius.",
        )
    with col_a3:
        dew_point = st.number_input(
            "Ponto de orvalho (°C)",
            min_value=FIELD_LIMITS["ponto_orvalho_c"][0],
            max_value=FIELD_LIMITS["ponto_orvalho_c"][1],
            step=0.1,
            key="pg_ponto_orvalho_c",
            disabled=campos_bloqueados,
            help="Quanto mais próximo da temperatura, maior a umidade do ar.",
        )

    st.markdown(
        '<div class="block-title">Umidade e Pressão</div>',
        unsafe_allow_html=True,
    )
    col_b1, col_b2, col_b3 = st.columns(3)
    with col_b1:
        humidity = st.number_input(
            "Umidade relativa (%)",
            min_value=FIELD_LIMITS["umidade_pct"][0],
            max_value=FIELD_LIMITS["umidade_pct"][1],
            step=1.0,
            key="pg_umidade_pct",
            disabled=campos_bloqueados,
            help="Percentual de vapor d'água no ar.",
        )
    with col_b2:
        pressure = st.number_input(
            "Pressão atmosférica (mb)",
            min_value=FIELD_LIMITS["pressao_mb"][0],
            max_value=FIELD_LIMITS["pressao_mb"][1],
            step=0.1,
            key="pg_pressao_mb",
            disabled=campos_bloqueados,
            help="Pressão em milibares. A estação de Ouro Branco opera "
            "aproximadamente entre 887 e 911 mb.",
        )
    with col_b3:
        radiation = st.number_input(
            "Radiação solar (kJ/m²)",
            min_value=FIELD_LIMITS["radiacao_kj_m2"][0],
            max_value=FIELD_LIMITS["radiacao_kj_m2"][1],
            step=10.0,
            key="pg_radiacao_kj_m2",
            disabled=campos_bloqueados,
            help="Energia solar incidente. Nuvens costumam reduzir esse valor.",
        )

    st.markdown(
        '<div class="block-title">Vento e Tempo</div>',
        unsafe_allow_html=True,
    )

    usar_hora_brasilia = False
    if not fonte_usa_hora_do_registro():
        usar_hora_brasilia = st.checkbox(
            "Usar hora atual de Brasília",
            value=True,
            key="usar_hora_brasilia",
            help="Quando marcado, o modelo usa automaticamente a hora atual de Brasília.",
        )
        if usar_hora_brasilia:
            st.info(
                "A previsão será calculada para a próxima hora a partir do "
                "horário atual de Brasília."
            )
        else:
            st.info(
                "Modo simulação: a previsão será calculada a partir da hora "
                "informada manualmente."
            )
    elif modo_local:
        st.info(
            "Neste modo, a hora considerada é a do último registro real "
            "do dataset local (não a hora do computador)."
        )
    else:
        st.info(
            "No modo INMET atual, a hora considerada é a da última medição "
            "disponível na estação A513 (não a hora do computador)."
        )

    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        wind_direction = st.number_input(
            "Direção do vento (°)",
            min_value=FIELD_LIMITS["vento_direcao_graus"][0],
            max_value=FIELD_LIMITS["vento_direcao_graus"][1],
            step=1.0,
            key="pg_vento_direcao_graus",
            disabled=campos_bloqueados,
            help="Direção de onde o vento sopra, em graus (0–360).",
        )
    with col_c2:
        wind_gust = st.number_input(
            "Rajada de vento (m/s)",
            min_value=FIELD_LIMITS["vento_rajada_ms"][0],
            max_value=FIELD_LIMITS["vento_rajada_ms"][1],
            step=0.1,
            key="pg_vento_rajada_ms",
            disabled=campos_bloqueados,
            help="Pico de velocidade do vento em metros por segundo.",
        )
    with col_c3:
        wind_speed = st.number_input(
            "Velocidade do vento (m/s)",
            min_value=FIELD_LIMITS["vento_velocidade_ms"][0],
            max_value=FIELD_LIMITS["vento_velocidade_ms"][1],
            step=0.1,
            key="pg_vento_velocidade_ms",
            disabled=campos_bloqueados,
            help="Velocidade média do vento em metros por segundo.",
        )
    with col_c4:
        if (not fonte_usa_hora_do_registro()) and usar_hora_brasilia:
            st.session_state["pg_hora"] = obter_hora_brasilia()
        hour = st.number_input(
            "Hora considerada pelo modelo",
            min_value=FIELD_LIMITS["hora"][0],
            max_value=FIELD_LIMITS["hora"][1],
            step=1,
            key="pg_hora",
            disabled=campos_bloqueados
            or ((not fonte_usa_hora_do_registro()) and usar_hora_brasilia),
            help=(
                "No INMET atual ou registro local: hora do registro. "
                "Na simulação: Brasília automática ou hora manual."
            ),
        )
        month = st.number_input(
            "Mês",
            min_value=FIELD_LIMITS["mes"][0],
            max_value=FIELD_LIMITS["mes"][1],
            step=1,
            key="pg_mes",
            disabled=campos_bloqueados,
            help="Mês do ano (1 a 12).",
        )

    current_inputs = {
        "precipitacao_mm": precipitation,
        "temperatura_c": temperature,
        "ponto_orvalho_c": dew_point,
        "umidade_pct": humidity,
        "pressao_mb": pressure,
        "radiacao_kj_m2": radiation,
        "vento_direcao_graus": wind_direction,
        "vento_rajada_ms": wind_gust,
        "vento_velocidade_ms": wind_speed,
        "hora": hour,
        "mes": month,
    }
    st.session_state["current_inputs"] = current_inputs

    janela_atual = formatar_janela_previsao(current_inputs["hora"])
    summary_chips = "".join(
        f'<span class="chip">{LABELS[feature]}: '
        f"<strong>{current_inputs[feature]:g} {UNITS[feature]}</strong></span>"
        for feature in INPUT_FEATURES
        if feature != "hora"
    )
    if modo_real:
        hora_label = f"Medição INMET A513: {int(current_inputs['hora']):02d}:00"
    elif modo_local:
        hora_label = (
            f"Registro local histórico: {int(current_inputs['hora']):02d}:00"
        )
    elif usar_hora_brasilia:
        hora_label = f"Horário atual de Brasília: {int(current_inputs['hora']):02d}:00"
    else:
        hora_label = f"Hora simulada: {int(current_inputs['hora']):02d}:00"
    summary_chips += (
        '<span class="chip">Hora considerada pelo modelo: '
        f"<strong>{hora_label}</strong></span>"
    )
    summary_chips += (
        f'<span class="chip">🕐 Janela prevista: <strong>{janela_atual}</strong></span>'
    )
    st.markdown(
        f"""
        <div class="current-data-card">
            <h4>📋 Condições atuais enviadas ao modelo</h4>
            <div class="desc">A previsão será calculada exatamente com os valores
            exibidos abaixo. A Brisa ClimaAI também usa esses mesmos dados quando
            você pergunta sobre a próxima hora.</div>
            <div class="chips">{summary_chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    submitted = st.button(
        "Calcular risco de chuva",
        type="primary",
        use_container_width=True,
        disabled=artifacts is None,
        key="btn_predict",
    )

    if artifact_error:
        st.error(
            "Não foi possível carregar o modelo. Exporte os quatro artefatos "
            f"do notebook para a pasta `models/`. Detalhe: {artifact_error}"
        )

    if submitted and artifacts:
        try:
            model_inputs = get_current_inputs_for_model()
            prediction, probability, ordered_features = predict_rain(
                model_inputs, artifacts
            )
            risk, _, _, _ = risk_details(probability)
            st.session_state["last_result"] = {
                "prediction": prediction,
                "probability": probability,
                "explanation": build_auto_explanation(current_inputs, risk),
                "janela": formatar_janela_previsao(current_inputs["hora"]),
            }
            st.session_state["last_inputs"] = current_inputs
            st.session_state["ordered_features"] = ordered_features
        except (ValueError, TypeError, AttributeError) as error:
            st.error(f"Não foi possível gerar a previsão: {error}")

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        risk, css_class, interpretation, emoji = risk_details(result["probability"])
        rain_label = (
            "Com chuva na próxima hora"
            if result["prediction"] == 1
            else "Sem chuva na próxima hora"
        )
        explanation = result.get(
            "explanation",
            build_auto_explanation(
                st.session_state.get("last_inputs", current_inputs), risk
            ),
        )
        janela_resultado = result.get(
            "janela",
            formatar_janela_previsao(
                st.session_state.get("last_inputs", current_inputs)["hora"]
            ),
        )

        st.markdown(
            f"""
            <div class="result-card {css_class}">
                <div class="eyebrow">{emoji} Classificação de risco · {risk.upper()}</div>
                <h2>{result["probability"]:.1%} de probabilidade</h2>
                <p><strong>Janela analisada:</strong> {janela_resultado}</p>
                <p><strong>Previsão do modelo:</strong> {rain_label}</p>
                <p>{interpretation}</p>
                <div class="explain">💡 {explanation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(
            int(round(result["probability"] * 100)),
            text="Probabilidade estimada de chuva na próxima hora",
        )
        st.caption(
            "Faixas: baixo < 20% · moderado entre 20% e 50% · alto ≥ 50%."
        )

        with st.expander("Ver dados enviados ao modelo"):
            last_inputs = st.session_state["last_inputs"]
            ordered_features = st.session_state.get(
                "ordered_features", INPUT_FEATURES
            )
            table_data = [
                {
                    "Variável": LABELS[feature],
                    "Valor": last_inputs[feature],
                    "Unidade": UNITS[feature],
                    "Feature": feature,
                }
                for feature in ordered_features
            ]
            st.dataframe(
                pd.DataFrame(table_data),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Variável": st.column_config.TextColumn("Medição"),
                    "Valor": st.column_config.NumberColumn("Valor", format="%.2f"),
                    "Unidade": st.column_config.TextColumn("Unidade"),
                    "Feature": st.column_config.TextColumn("Nome técnico"),
                },
            )
            st.caption(
                "A ordem das colunas segue exatamente `features_chuva.joblib`."
            )


def renderizar_assistente():
    """Página do assistente: chat com a Brisa ClimaAI."""
    st.markdown(f"### Assistente ClimaAI — {ASSISTANT_NAME}")
    st.caption(
        "Pergunte “chove na próxima hora?” para eu usar o modelo com os dados "
        "da Previsão Guiada. Para amanhã/fim de semana, indico fontes oficiais."
    )

    st.markdown('<div class="chat-panel">', unsafe_allow_html=True)
    for message in st.session_state["chat_history"]:
        safe_text = format_chat_html(message["content"])
        if message["role"] == "user":
            st.markdown(
                f"""
                <div class="chat-user">
                    <div class="chat-role">Você</div>
                    <div class="chat-text">{safe_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="chat-bot">
                    <div class="chat-role">{ASSISTANT_NAME}</div>
                    <div class="chat-text">{safe_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    with st.form("assistant_form", clear_on_submit=True):
        user_question = st.text_input(
            "Sua pergunta para a Brisa",
            placeholder="Ex.: chove na próxima hora?  |  vai chover no fim de semana?",
        )
        ask = st.form_submit_button(
            "Perguntar", type="primary", use_container_width=True
        )

    if ask and user_question.strip():
        reply = assistant_reply(user_question, artifacts=artifacts)
        st.session_state["chat_history"].append(
            {"role": "user", "content": user_question.strip()}
        )
        st.session_state["chat_history"].append(
            {"role": "assistant", "content": reply}
        )
        st.rerun()

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown("**Sugestões rápidas**")
    suggestions = [
        "Chove na próxima hora?",
        "Vai chover no fim de semana?",
        "Como usar a Previsão Guiada?",
        "O que significa risco alto?",
        "Diferença entre previsão oficial e o modelo",
    ]
    sug_cols = st.columns(len(suggestions))
    for col, suggestion in zip(sug_cols, suggestions):
        with col:
            if st.button(suggestion, key=f"sug_{suggestion}", use_container_width=True):
                reply = assistant_reply(suggestion, artifacts=artifacts)
                st.session_state["chat_history"].append(
                    {"role": "user", "content": suggestion}
                )
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": reply}
                )
                st.rerun()

def renderizar_sobre():
    """Página institucional: contexto, métricas e aplicações."""
    st.markdown("### Sobre o Projeto")
    st.write(
        "O **ClimaAI Ouro Branco** é um projeto acadêmico de Machine Learning "
        "aplicado ao clima local. Ele usa dados históricos públicos do INMET "
        "para estimar o risco de chuva na próxima hora, com foco em clareza, "
        "responsabilidade e possível demonstração institucional."
    )

    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            <div class="info-card">
                <h3>📡 Dados públicos</h3>
                <p>Séries históricas do INMET para Ouro Branco–MG. Transparência
                e reprodutibilidade como base do projeto.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-card">
                <h3>🌲 Machine Learning</h3>
                <p>Random Forest Classifier com pipeline de imputação e
                padronização. Inferência apenas — sem retreino na interface.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="info-card">
                <h3>🏙️ Aplicação para Ouro Branco</h3>
                <p>Aproxima ciência de dados e realidade local: educação climática,
                inovação pública e apoio a estudos municipais.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="info-card">
                <h3>⚠️ Limitações</h3>
                <p>Não substitui alertas oficiais, Defesa Civil ou previsão
                profissional. É estimativa probabilística com base em dados históricos.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### Métricas do modelo final (Random Forest)")

    metric_values = [
        ("Acurácia", "94,25%"),
        ("Precisão", "71,70%"),
        ("Recall", "47,16%"),
        ("F1-Score", "56,90%"),
        ("AUC", "91,50%"),
    ]
    metric_columns = st.columns(5)
    for column, (label, value) in zip(metric_columns, metric_values):
        with column:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="value">{value}</div>
                    <div class="label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### Fontes de dados na aplicação")
    st.markdown(
        """
        A interface oferece três fontes para alimentar a Previsão Guiada e a Brisa:

        1. **Dados reais atuais do INMET A513** — quando a API pública está
           disponível, usa a medição horária mais recente da estação automática
           de Ouro Branco-MG.
        2. **Último registro real do dataset local** — usa o registro mais recente
           do arquivo processado do projeto. É um dado **real e histórico**, útil
           para demonstração offline e reprodutível quando a API falha.
        3. **Simulação manual** — permite testar cenários ilustrativos ajustando
           os campos; não representa medição em tempo real.

        **Responsabilidade:** a disponibilidade da medição atual depende da API
        pública do INMET; o registro local é real, mas não é tempo real; a
        simulação é apenas ilustrativa. O projeto **não substitui** INMET,
        Defesa Civil ou previsão meteorológica oficial.
        """
    )

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### Possíveis aplicações")
    apps = [
        ("🎓", "Educação climática", "Material didático e sensibilização sobre clima e IA."),
        ("💡", "Inovação pública", "Demonstração de uso responsável de dados abertos."),
        ("🔬", "Estudos locais", "Apoio a pesquisas e trabalhos acadêmicos sobre a região."),
        ("🏗️", "Planejamento urbano", "Insumo exploratório para discussões técnicas."),
        ("🛡️", "Prevenção e conscientização", "Cultura de atenção ao tempo, sem alerta oficial."),
    ]
    for icon, title, text in apps:
        st.markdown(f"**{icon} {title}** — {text}")

    st.warning(
        "Este é um projeto acadêmico. Os resultados não substituem alertas, "
        "boletins ou previsões de órgãos meteorológicos oficiais nem orientações "
        "da Defesa Civil."
    )


# ---------------------------------------------------------------------------
# Hero + navegação principal (st.radio horizontal, no lugar de st.tabs)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="badge">PRODUTO · MACHINE LEARNING · OURO BRANCO-MG</div>
        <h1>ClimaAI Ouro Branco</h1>
        <p>Inteligência Artificial aplicada ao risco de chuva na próxima hora</p>
    </div>
    """,
    unsafe_allow_html=True,
)

pagina = st.radio(
    "Navegação principal",
    [
        "🏠 Início",
        "🌧️ Previsão Guiada",
        "💬 Brisa ClimaAI",
        "📌 Sobre o Projeto",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="pagina_nav",
)

# Garante dados para a Brisa mesmo antes de abrir a Previsão Guiada
if all(f"pg_{feature}" in st.session_state for feature in INPUT_FEATURES):
    st.session_state["current_inputs"] = {
        feature: st.session_state[f"pg_{feature}"]
        for feature in INPUT_FEATURES
    }
elif "current_inputs" not in st.session_state:
    st.session_state["current_inputs"] = dict(scenario)

if pagina == "🏠 Início":
    renderizar_inicio()

elif pagina == "🌧️ Previsão Guiada":
    renderizar_previsao_guiada()

elif pagina == "💬 Brisa ClimaAI":
    renderizar_assistente()

elif pagina == "📌 Sobre o Projeto":
    renderizar_sobre()
