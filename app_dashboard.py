import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import altair as alt # Usado internamente pelo Streamlit para gráficos

# ----------------------------------------------------------------------
# 1. CARREGAMENTO DOS DADOS DE AVALIAÇÃO DO MODELO LSTM
# Assumimos que estes arquivos foram gerados no Passo 5
# ----------------------------------------------------------------------
try:
    y_test_true = pd.read_csv('Y_test_true_lstm.csv', index_col=0, parse_dates=True)
    y_test_pred = pd.read_csv('Y_test_predicted_lstm.csv', index_col=0, parse_dates=True)
except FileNotFoundError:
    st.error("Erro: Arquivos 'Y_test_true_lstm.csv' ou 'Y_test_predicted_lstm.csv' não encontrados. Por favor, execute o Passo 5 primeiro.")
    st.stop()

# ----------------------------------------------------------------------
# 2. DEFINIÇÃO DE CONSTANTES E MÉTRICAS (Simulação de RNF-P01)
# Usaremos os valores finais do LSTM, mesmo que não atendam o requisito R²
# ----------------------------------------------------------------------
MSE = 0.2123
R2_SCORE = -0.0173
LIMIAR_RISCO_CHUVA = 1.0 # mm (Definido para RF007)

# ----------------------------------------------------------------------
# 3. INTERFACE DO USUÁRIO (RNF-U01)
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Previsão de Chuva BH - IA",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌧️ Previsão de Chuva - Belo Horizonte (Pampulha)")
st.caption("Protótipo gerado integralmente por plataformas de IA (Gemini/Scikit-learn/Keras) para avaliação do volume de precipitação em 24h.")

# ----------------------------------------------------------------------
# 4. MÉTRICAS DE PERFORMANCE (RNF-P01 e RNF-U01)
# ----------------------------------------------------------------------
st.header("1. Performance do Modelo LSTM (24h)")

col1, col2, col3 = st.columns(3)

# Exibe MSE
col1.metric(
    label="Erro Quadrático Médio (MSE)",
    value=f"{MSE:.4f}",
    delta="✅ Requisito MSE ATENDIDO (< 0.5)",
    delta_color="normal"
)

# Exibe R² Score
col2.metric(
    label="Coeficiente de Determinação (R²)",
    value=f"{R2_SCORE:.4f}",
    delta="❌ Requisito R² NÃO ATENDIDO (> 0.8)",
    delta_color="inverse"
)

# ----------------------------------------------------------------------
# 5. INDICADOR DE EVENTO EXTREMO (RF007)
# ----------------------------------------------------------------------
previsoes_acima_risco = y_test_pred[y_test_pred.iloc[:, 0] > LIMIAR_RISCO_CHUVA]

if not previsoes_acima_risco.empty:
    st.warning(
        f"🚨 ALERTA DE RISCO: {previsoes_acima_risco.shape[0]} previsões (24h à frente) superam o limite de {LIMIAR_RISCO_CHUVA} mm. Consulte o gráfico de detalhes abaixo.",
        icon="⚠️"
    )
else:
    st.info("Nenhuma previsão de chuva intensa (acima de 1.0 mm) nas próximas horas do período de teste.", icon="👍")


# ----------------------------------------------------------------------
# 6. VISUALIZAÇÃO DA SÉRIE TEMPORAL (RF005, RF006)
# ----------------------------------------------------------------------
st.header("2. Comparação: Chuva Real vs. Previsão (Período de Teste)")

# Combina as séries em um único DataFrame para o Streamlit
df_plot = pd.DataFrame({
    'Real': y_test_true.iloc[:, 0],
    'Previsto': y_test_pred.iloc[:, 0]
})

# Renomeia o índice (Datetime) para ser uma coluna chamada 'Data/Hora'
df_plot.index.name = 'Data/Hora'
df_plot = df_plot.reset_index()


st.line_chart(
    data=df_plot,
    x='Data/Hora',
    y=['Real', 'Previsto'],
    height=400,
    use_container_width=True
)

st.caption("Gráfico interativo: Passe o mouse para ver detalhes. Nota: A baixa acurácia (R²) do modelo é visível, com a previsão (laranja) falhando em capturar os picos de chuva.")

# ----------------------------------------------------------------------
# 7. DOWNLOAD DE DADOS (RF004 - Manutenibilidade)
# ----------------------------------------------------------------------
@st.cache_data
def convert_df_to_csv(df):
    # Converte o DF combinado para CSV para download
    return df.to_csv().encode('utf-8')

st.sidebar.download_button(
    label="⬇️ Baixar Dados de Teste (Real vs Previsto)",
    data=convert_df_to_csv(df_plot),
    file_name='dados_avaliacao_bh.csv',
    mime='text/csv',
)
st.sidebar.caption("Dados gerados pelo modelo LSTM para a documentação.")