import streamlit as st
import pandas as pd
import requests
from typing import List

# URL do seu Backend FastAPI (Porta padrão)
API_URL = "http://127.0.0.1:8000/predict/"

# ----------------------------------------------------------------------
# 1. CARREGAMENTO DOS DADOS E METRICAS (Para a seção de Validação Histórica)
# ----------------------------------------------------------------------
try:
    # Carregamos os resultados de teste do Passo 7 para mostrar o desempenho histórico
    y_test_true = pd.read_csv('Y_test_true_lstm.csv', index_col=0, parse_dates=True)
    y_test_pred = pd.read_csv('Y_test_predicted_lstm.csv', index_col=0, parse_dates=True)
    
    # Usamos os resultados de CLASSIFICAÇÃO (Passo 7)
    ACCURACY = 0.9810
    F1_SCORE = 0.9716
    
    df_plot = pd.DataFrame({'Real': y_test_true.iloc[:, 0].apply(lambda x: 1 if x > 0 else 0), 
                            'Previsto': y_test_pred.iloc[:, 0].apply(lambda x: 1 if x > 0.5 else 0)})
    df_plot.index.name = 'Data/Hora'
    df_plot = df_plot.reset_index()

except FileNotFoundError:
    st.error("Arquivos de avaliação histórica não encontrados. Exibindo apenas a interface de predição em tempo real.")
    ACCURACY = 0.0
    F1_SCORE = 0.0
    df_plot = None
    

# ----------------------------------------------------------------------
# 2. DEFINIÇÃO DA INTERFACE E FUNÇÃO DE PREDIÇÃO
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Previsão de Chuva BH - Software IA",
    layout="wide"
)

st.title("🌧️ Software de Previsão de Chuva - Belo Horizonte")
st.caption("Frontend Streamlit (IA-Generated) + Backend FastAPI (IA-Generated) + Modelo ML (IA-Generated)")

# Função para chamar a API
def get_prediction(features):
    """Envia features para a API FastAPI e retorna a resposta JSON."""
    try:
        response = requests.post(API_URL, json=features)
        response.raise_for_status() # Levanta exceção para status codes 4xx/5xx
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("ERRO: O Backend (FastAPI) não está rodando. Por favor, inicie a API em http://127.0.0.1:8000/ antes de predizer.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"Erro na API: {e}. Verifique o formato dos dados.")
        return None

# ----------------------------------------------------------------------
# 3. SEÇÃO DE PREDIÇÃO EM TEMPO REAL (Simulada)
# ----------------------------------------------------------------------
st.header("1. Predição em Tempo Real (Via API FastAPI)")
st.markdown("Insira os 12 valores de lag (variáveis meteorológicas nas últimas 1h e 24h) para obter a previsão de chuva daqui a 24h.")

# Definição dos campos de entrada (12 features)
features_input = {}
cols = st.columns(6) # 6 colunas para organização visual

feature_names = [
    ("Precipitação T-1h", "precip_lag_1h", 0.0), 
    ("Precipitação T-24h", "precip_lag_24h", 0.0), 
    ("Pressão T-1h", "pressao_lag_1h", 918.0), 
    ("Pressão T-24h", "pressao_lag_24h", 918.0),
    ("Temp Ar T-1h", "temp_ar_lag_1h", 20.0), 
    ("Temp Ar T-24h", "temp_ar_lag_24h", 20.0), 
    ("Temp Orvalho T-1h", "temp_orv_lag_1h", 15.0), 
    ("Temp Orvalho T-24h", "temp_orv_lag_24h", 15.0), 
    ("Umidade T-1h", "umidade_lag_1h", 80.0), 
    ("Umidade T-24h", "umidade_lag_24h", 80.0), 
    ("Vento T-1h", "vento_lag_1h", 1.0), 
    ("Vento T-24h", "vento_lag_24h", 1.0)
]

for i, (label, key, default) in enumerate(feature_names):
    col = cols[i % 6]
    features_input[key] = col.number_input(label, value=default, key=key)

# Botão de Predição
if st.button("Obter Previsão de Chuva (24h)"):
    # Prepara os dados para o formato JSON esperado pela API
    payload = {
        "precip_lag_1h": float(features_input["precip_lag_1h"]),
        "precip_lag_24h": float(features_input["precip_lag_24h"]),
        "pressao_lag_1h": float(features_input["pressao_lag_1h"]),
        "pressao_lag_24h": float(features_input["pressao_lag_24h"]),
        "temp_ar_lag_1h": float(features_input["temp_ar_lag_1h"]),
        "temp_ar_lag_24h": float(features_input["temp_ar_lag_24h"]),
        "temp_orv_lag_1h": float(features_input["temp_orv_lag_1h"]),
        "temp_orv_lag_24h": float(features_input["temp_orv_lag_24h"]),
        "umidade_lag_1h": float(features_input["umidade_lag_1h"]),
        "umidade_lag_24h": float(features_input["umidade_lag_24h"]),
        "vento_lag_1h": float(features_input["vento_lag_1h"]),
        "vento_lag_24h": float(features_input["vento_lag_24h"])
    }
    
    # Chama a API
    result = get_prediction(payload)
    
    if result:
        st.subheader(f"Resultado da Predição: {result['status']}")
        
        if result['previsao_binaria'] == 1:
            st.success(f"☔ {result['mensagem']} Probabilidade: {float(result['probabilidade_chuva'])*100:.2f}%")
        else:
            st.info(f"☀️ {result['mensagem']} Probabilidade: {float(result['probabilidade_chuva'])*100:.2f}%")
        
        with st.expander("Detalhes da Resposta da API"):
            st.json(result)

# ----------------------------------------------------------------------
# 4. VALIDAÇÃO HISTÓRICA E MÉTRICAS (Daqui para baixo é como o Passo 6)
# ----------------------------------------------------------------------
st.header("2. Validação Histórica do Modelo de Classificação")

col1, col2 = st.columns(2)

col1.metric(label="Acurácia (Accuracy Score)", value=f"{ACCURACY:.4f}", delta="98.1% de acerto")
col2.metric(label="Métrica F1 (F1 Score)", value=f"{F1_SCORE:.4f}", delta="Validação do acerto para classes desbalanceadas")

st.markdown("---")

if df_plot is not None:
    st.subheader("Comparação: Chove (1) vs. Não Chove (0) - Período de Teste")
    st.line_chart(
        data=df_plot,
        x='Data/Hora',
        y=['Real', 'Previsto'],
        height=300,
        use_container_width=True
    )

    st.caption("O R² (Regressão) foi abandonado em favor da Acurácia de Classificação.")