import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import uvicorn
import numpy as np
from typing import List

# ----------------------------------------------------------------------
# 1. CARREGAMENTO DO MODELO (Requisito de Código/Validação)
# ----------------------------------------------------------------------
try:
    # Carrega o modelo treinado no Passo 7
    MODEL = joblib.load('modelo_classificacao.pkl')
    # Extrai a lista de features que o modelo espera (ordem CRUCIAL)
    # Assumindo a ordem das features criadas no Passo 7
    FEATURE_COLUMNS = [
        'PRECIPITACAO_TOTAL_MM_lag_1h', 'PRECIPITACAO_TOTAL_MM_lag_24h', 
        'PRESSAO_ATM_HORARIA_lag_1h', 'PRESSAO_ATM_HORARIA_lag_24h', 
        'TEMPERATURA_AR_HORARIA_lag_1h', 'TEMPERATURA_AR_HORARIA_lag_24h', 
        'TEMPERATURA_ORVALHO_lag_1h', 'TEMPERATURA_ORVALHO_lag_24h', 
        'UMIDADE_RELATIVA_AR_lag_1h', 'UMIDADE_RELATIVA_AR_lag_24h',
        'VELOCIDADE_VENTO_HORARIA_lag_1h', 'VELOCIDADE_VENTO_HORARIA_lag_24h'
    ]
except FileNotFoundError:
    print("ERRO: Arquivo 'modelo_classificacao.pkl' não encontrado. Salve o modelo treinado do Passo 7 antes de rodar a API.")
    exit(1)


# Inicialização da API
app = FastAPI(title="API de Predição de Chuva BH (IA-Generated)")

# ----------------------------------------------------------------------
# 2. DEFINIÇÃO DO MODELO DE ENTRADA (Pydantic - Geração de Código)
# ----------------------------------------------------------------------
class WeatherFeatures(BaseModel):
    # O Pydantic gera a validação automática para a API
    # As 12 features de lag (T-1h e T-24h para 6 variáveis)
    precip_lag_1h: float
    precip_lag_24h: float
    pressao_lag_1h: float
    pressao_lag_24h: float
    temp_ar_lag_1h: float
    temp_ar_lag_24h: float
    temp_orv_lag_1h: float
    temp_orv_lag_24h: float
    umidade_lag_1h: float
    umidade_lag_24h: float
    vento_lag_1h: float
    vento_lag_24h: float
    
# ----------------------------------------------------------------------
# 3. ENDPOINT DE PREDIÇÃO (Geração de Código + Lógica de ML)
# ----------------------------------------------------------------------
@app.get("/")
def home():
    return {"message": "API de Predição de Chuva (Classificação) - BH Pampulha"}

@app.post("/predict/")
def predict_rainfall(data: WeatherFeatures):
    """
    Recebe os dados meteorológicos e retorna a previsão de chuva para 24h.
    """
    
    # 3b. Conversão dos dados de entrada para DataFrame
    input_data = data.model_dump()
    
    # Mapeia as chaves do Pydantic Model para as colunas que o modelo espera
    # Esta etapa é crucial para garantir a ordem correta das features
    ordered_values = [
        input_data['precip_lag_1h'], input_data['precip_lag_24h'], 
        input_data['pressao_lag_1h'], input_data['pressao_lag_24h'], 
        input_data['temp_ar_lag_1h'], input_data['temp_ar_lag_24h'], 
        input_data['temp_orv_lag_1h'], input_data['temp_orv_lag_24h'], 
        input_data['umidade_lag_1h'], input_data['umidade_lag_24h'],
        input_data['vento_lag_1h'], input_data['vento_lag_24h']
    ]
    
    input_df = pd.DataFrame([ordered_values], columns=FEATURE_COLUMNS)

    # 3c. Faz a predição
    prediction = MODEL.predict(input_df)[0]
    
    # 3c. Calcula a probabilidade (predict_proba)
    # [prob_nao_chove, prob_chove]
    probability_chove = MODEL.predict_proba(input_df)[0][1] 

    # 3d. Retorna a resposta JSON
    if prediction == 1:
        resultado = "Sim, há alta probabilidade de chuva nas próximas 24h."
        status = "ALERTA - CHUVA"
    else:
        resultado = "Não, a probabilidade de chuva é baixa nas próximas 24h."
        status = "NORMAL"

    return {
        "status": status,
        "previsao_binaria": int(prediction),
        "probabilidade_chuva": f"{probability_chove:.4f}",
        "mensagem": resultado,
        "features_recebidas": input_df.iloc[0].to_dict()
    }

# Bloco de execução local
if __name__ == "__main__":
    # Rodar a API localmente. Acesse http://127.0.0.1:8000/docs
    uvicorn.run(app, host="127.0.0.1", port=8000)