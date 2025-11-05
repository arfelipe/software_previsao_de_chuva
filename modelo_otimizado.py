import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------------------
# 1. DEFINIÇÃO DOS ARQUIVOS E CARREGAMENTO
# Certifique-se de que estes nomes correspondem aos arquivos na sua pasta.
# ----------------------------------------------------------------------
file_2024 = "INMET_SE_MG_A521_BELO HORIZONTE (PAMPULHA)_01-01-2024_A_31-12-2024.CSV"
file_2025 = "INMET_SE_MG_A521_BELO HORIZONTE - PAMPULHA_01-01-2025_A_31-10-2025.CSV"

def load_and_clean_data(file_name):
    """Carrega, limpa e padroniza o DataFrame do INMET."""
    # O encoding latin-1 e skiprows=8 são cruciais para dados do INMET
    df = pd.read_csv(file_name, delimiter=';', skiprows=8, encoding='latin-1', na_values=['', 'NaN', ' '])
    
    # 1. Limpeza dos Nomes das Colunas
    # Os nomes estão em português com caracteres especiais, vamos padronizar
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
    
    # Adicionar todas as colunas para garantir que não percamos dados
    df.columns = [col_mapping.get(col, col) for col in df.columns]

    # Selecionar as colunas de interesse
    cols_to_use = list(col_mapping.values())
    df_cleaned = df[cols_to_use].copy()
    
    # 2. Conversão para Numérico e Datetime
    for col in df_cleaned.columns:
        if col not in ['Data', 'Hora UTC']:
            # Substituir vírgula por ponto decimal
            df_cleaned[col] = df_cleaned[col].astype(str).str.replace(',', '.', regex=False)
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors='coerce')
    
    # Criação da coluna DateTime
    df_cleaned['DateTime'] = pd.to_datetime(
        df_cleaned['Data'] + ' ' + df_cleaned['Hora UTC'].str.replace(' UTC', ''), 
        format='%Y/%m/%d %H%M'
    )

    df_cleaned.set_index('DateTime', inplace=True)
    df_cleaned.drop(columns=['Data', 'Hora UTC'], inplace=True)

    return df_cleaned

# Carregamento, limpeza e concatenação (Corrige NameError)
df_2024 = load_and_clean_data(file_2024)
df_2025 = load_and_clean_data(file_2025)
df_combined = pd.concat([df_2024, df_2025]).sort_index()
# df_combined AGORA É O SEU DATAFRAME PRINCIPAL
# ----------------------------------------------------------------------

def create_advanced_features(df, target_col='PRECIPITACAO_TOTAL_MM', lags=[1, 24]):
    """
    Cria a variável alvo e features de lag para todas as variáveis.
    """
    df_features = df.copy()

    # Variável Alvo (Y): Chuva daqui a 24h
    df_features['target_precip'] = df_features[target_col].shift(-24)
    
    # 2. Engenharia de Features Aprimorada: Lags para TODAS as colunas
    for col in df.columns:
        for lag in lags:
            df_features[f'{col}_lag_{lag}h'] = df_features[col].shift(lag)

    return df_features.drop(columns=df.columns, errors='ignore')

def train_and_evaluate_v2(df_features, test_size=0.2):
    """
    Realiza o pré-processamento, treinamento e avaliação do modelo v2.
    """
    # 3. Limpeza e Target Definition
    df_clean = df_features.dropna(subset=['target_precip'])
    
    X = df_clean.drop('target_precip', axis=1)
    Y = df_clean['target_precip']

    # Divisão Cronológica
    split_point = int(len(df_clean) * (1 - test_size))
    
    X_train_full = X.iloc[:split_point]
    X_test_full = X.iloc[split_point:]
    Y_train = Y.iloc[:split_point]
    Y_test = Y.iloc[split_point:]

    # 4. Pré-Processamento (Pipeline): Imputação e Escalonamento
    # Usaremos um pipeline para tratar NaNs nas features e escalonar
    # O SimpleImputer preenche NaNs que não são dos 'lags' (os lags já foram limpos pelo dropna no target)
    preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 5. Treinamento: Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    # Pipeline de Pré-processamento + Modelo
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])

    print("Iniciando treinamento do Random Forest Regressor (Otimizado)...")
    full_pipeline.fit(X_train_full, Y_train)
    print("Treinamento concluído.")

    # 6. Avaliação
    Y_pred = full_pipeline.predict(X_test_full)

    mse = mean_squared_error(Y_test, Y_pred)
    r2 = r2_score(Y_test, Y_pred)

    print("\n--- Resultados da Avaliação Otimizada (RNF-P01) ---")
    print(f"Erro Quadrático Médio (MSE): {mse:.4f}")
    print(f"Coeficiente de Determinação (R² Score): {r2:.4f}")
    print("---------------------------------------------------")
    
    # 7. Visualização (Validação)
    plt.figure(figsize=(15, 6))
    
    # Para visualização, vamos focar nos últimos 30 dias do teste para melhor clareza
    Y_test_plot = Y_test.tail(30*24)
    Y_pred_plot = pd.Series(Y_pred, index=X_test_full.index).tail(30*24)
    
    plt.plot(Y_test_plot.index, Y_test_plot.values, label='Real (Y_Test)', color='blue')
    plt.plot(Y_pred_plot.index, Y_pred_plot.values, label='Previsto (Y_Pred)', color='red', linestyle='--')
    
    plt.title('Comparação: Previsão de Chuva (24h) vs. Real - Últimos 30 Dias de Teste', fontsize=14)
    plt.xlabel('Data/Hora', fontsize=12)
    plt.ylabel('Precipitação Total (mm)', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Salva o gráfico
    plt.savefig('validacao_modelo_v2.png')
    print("Gráfico de validação salvo como 'validacao_modelo_v2.png'")

    return full_pipeline, mse, r2, Y_test, Y_pred

# Execução do Pipeline Otimizado
df_features = create_advanced_features(df_combined)
model_v2, mse_v2, r2_v2, Y_test_v2, Y_pred_v2 = train_and_evaluate_v2(df_features)