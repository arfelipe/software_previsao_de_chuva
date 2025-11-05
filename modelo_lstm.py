import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------------------------------------------
# 1. DEFINIÇÃO DOS ARQUIVOS E CARREGAMENTO (Reutilizando a lógica do Passo 4)
# ----------------------------------------------------------------------
file_2024 = "INMET_SE_MG_A521_BELO HORIZONTE (PAMPULHA)_01-01-2024_A_31-12-2024.CSV"
file_2025 = "INMET_SE_MG_A521_BELO HORIZONTE - PAMPULHA_01-01-2025_A_31-10-2025.CSV"

def load_and_clean_data(file_name):
    """Carrega, limpa e padroniza o DataFrame do INMET."""
    df = pd.read_csv(file_name, delimiter=';', skiprows=8, encoding='latin-1', na_values=['', 'NaN', ' '])
    
    col_mapping = {
        'Data': 'Data',
        'Hora UTC': 'Hora UTC',
        df.columns[2]: 'PRECIPITACAO_TOTAL_MM',
        df.columns[3]: 'PRESSAO_ATM_HORARIA',
        df.columns[7]: 'TEMPERATURA_AR_HORARIA',
        df.columns[8]: 'TEMPERATURA_ORVALHO',
        df.columns[15]: 'UMIDADE_RELATIVA_AR',
        df.columns[18]: 'VELOCIDADE_VENTO_HORARIA'
    }
    
    df.columns = [col_mapping.get(col, col) for col in df.columns]
    cols_to_use = list(col_mapping.values())
    df_cleaned = df[cols_to_use].copy()
    
    for col in df_cleaned.columns:
        if col not in ['Data', 'Hora UTC']:
            df_cleaned[col] = df_cleaned[col].astype(str).str.replace(',', '.', regex=False)
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
    
    df_cleaned['DateTime'] = pd.to_datetime(
        df_cleaned['Data'] + ' ' + df_cleaned['Hora UTC'].str.replace(' UTC', ''), 
        format='%Y/%m/%d %H%M'
    )

    df_cleaned.set_index('DateTime', inplace=True)
    df_cleaned.drop(columns=['Data', 'Hora UTC'], inplace=True)
    # Preenche NaNs restantes com mediana ANTES da criação de features para maximizar dados
    df_cleaned = df_cleaned.fillna(df_cleaned.median())

    return df_cleaned

df_2024 = load_and_clean_data(file_2024)
df_2025 = load_and_clean_data(file_2025)
df_combined = pd.concat([df_2024, df_2025]).sort_index()
# ----------------------------------------------------------------------

def create_lstm_features(df, target_col='PRECIPITACAO_TOTAL_MM', lags=[1, 24]):
    """
    Cria a variável alvo e features de lag para todas as variáveis, 
    preparando os dados para o LSTM.
    """
    df_features = df.copy()

    # 3. Variável Alvo: Chuva daqui a 24h
    df_features['target_precip'] = df_features[target_col].shift(-24)
    
    # 2. Engenharia de Features: Lags para TODAS as colunas
    for col in df.columns:
        for lag in lags:
            df_features[f'{col}_lag_{lag}h'] = df_features[col].shift(lag)

    # Remove as colunas originais
    df_features = df_features.drop(columns=df.columns, errors='ignore')
    
    return df_features

def train_and_evaluate_lstm(df_features, test_size=0.2):
    """
    Prepara, treina e avalia o modelo LSTM.
    """
    # 4a. Remoção de NaNs (resultantes dos lags e do target)
    df_clean = df_features.dropna()
    
    X = df_clean.drop('target_precip', axis=1).values
    Y = df_clean['target_precip'].values

    # 4b. Divisão Cronológica
    split_point = int(len(df_clean) * (1 - test_size))
    
    X_train = X[:split_point]
    X_test = X[split_point:]
    Y_train = Y[:split_point]
    Y_test = Y[split_point:]

    # Escalonamento (Essencial para Redes Neurais)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4c. Reformatar para LSTM (samples, timesteps, features)
    # Neste caso, 1 timestep = 1 hora (apenas features de lag)
    timesteps = 1 
    X_train_lstm = X_train_scaled.reshape(X_train_scaled.shape[0], timesteps, X_train_scaled.shape[1])
    X_test_lstm = X_test_scaled.reshape(X_test_scaled.shape[0], timesteps, X_test_scaled.shape[1])

    # 5a. Geração e Compilação do Modelo
    model = Sequential()
    # Camada LSTM com 50 unidades, input_shape: (timesteps, features)
    model.add(LSTM(50, activation='relu', input_shape=(timesteps, X_train_lstm.shape[2])))
    # Camada Densa de Saída (Regressão: 1 saída)
    model.add(Dense(1)) 
    
    model.compile(optimizer='adam', loss='mse')
    
    print("\nIniciando treinamento do Modelo LSTM...")
    # 5b. Treinamento
    history = model.fit(
        X_train_lstm, 
        Y_train, 
        epochs=10, 
        batch_size=32, 
        verbose=1,
        validation_data=(X_test_lstm, Y_test)
    )
    print("Treinamento concluído.")

    # 6. Avaliação Final
    Y_pred = model.predict(X_test_lstm)
    Y_pred_flat = Y_pred.flatten() # Retorna a previsão para o formato 1D

    mse = mean_squared_error(Y_test, Y_pred_flat)
    r2 = r2_score(Y_test, Y_pred_flat)

    print("\n--- Resultados da Avaliação LSTM (RNF-P01 - Final) ---")
    print(f"Erro Quadrático Médio (MSE): {mse:.4f}")
    print(f"Coeficiente de Determinação (R² Score): {r2:.4f}")
    print("-----------------------------------------------------")
    
    # Salva os resultados de teste para o Passo 6 (Dashboard)
    test_index = df_clean.iloc[split_point:].index
    pd.Series(Y_test, index=test_index, name='Y_test_true').to_csv('Y_test_true_lstm.csv')
    pd.Series(Y_pred_flat, index=test_index, name='Y_pred_model').to_csv('Y_test_predicted_lstm.csv')

    return model, mse, r2

# Execução do Pipeline LSTM
df_features_lstm = create_lstm_features(df_combined)
model_lstm, mse_lstm, r2_lstm = train_and_evaluate_lstm(df_features_lstm)