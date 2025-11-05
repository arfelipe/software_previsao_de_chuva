import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, make_scorer, recall_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV 
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline 
import matplotlib.pyplot as plt
import seaborn as sns 
import joblib 

# ----------------------------------------------------------------------
# 1. DEFINIÇÃO DOS ARQUIVOS E CARREGAMENTO
# ----------------------------------------------------------------------
file_2024 = "INMET_SE_MG_A521_BELO HORIZONTE (PAMPULHA)_01-01-2024_A_31-12-2024.CSV"
file_2025 = "INMET_SE_MG_A521_BELO HORIZONTE - PAMPULHA_01-01-2025_A_31-10-2025.CSV"

def load_and_clean_data(file_name):
    """Carrega, limpa e padroniza o DataFrame do INMET."""
    df = pd.read_csv(file_name, delimiter=';', skiprows=8, encoding='latin-1', na_values=['', 'NaN', ' '])
    
    col_mapping = {
        'Data': 'Data', 'Hora UTC': 'Hora UTC',
        df.columns[2]: 'PRECIPITACAO_TOTAL_MM', df.columns[3]: 'PRESSAO_ATM_HORARIA',
        df.columns[7]: 'TEMPERATURA_AR_HORARIA', df.columns[8]: 'TEMPERATURA_ORVALHO',
        df.columns[15]: 'UMIDADE_RELATIVA_AR', df.columns[18]: 'VELOCIDADE_VENTO_HORARIA'
    }
    df.columns = [col_mapping.get(col, col) for col in df.columns]
    cols_to_use = list(col_mapping.values())
    df_cleaned = df[cols_to_use].copy()
    
    for col in df_cleaned.columns:
        if col not in ['Data', 'Hora UTC']:
            df_cleaned[col] = pd.to_numeric(df_cleaned[col].astype(str).str.replace(',', '.', regex=False), errors='coerce')
    
    df_cleaned['DateTime'] = pd.to_datetime(
        df_cleaned['Data'] + ' ' + df_cleaned['Hora UTC'].str.replace(' UTC', ''), format='%Y/%m/%d %H%M'
    )
    df_cleaned.set_index('DateTime', inplace=True)
    df_cleaned.drop(columns=['Data', 'Hora UTC'], inplace=True)
    df_cleaned = df_cleaned.fillna(df_cleaned.median())
    return df_cleaned

df_2024 = load_and_clean_data(file_2024)
df_2025 = load_and_clean_data(file_2025)
df_combined = pd.concat([df_2024, df_2025]).sort_index()
# ----------------------------------------------------------------------

def create_classification_features(df, target_col='PRECIPITACAO_TOTAL_MM', lags=[1, 24]):
    """Cria a variável alvo binária e features de lag para todas as variáveis."""
    df_features = df.copy()

    for col in df.columns:
        for lag in lags:
            df_features[f'{col}_lag_{lag}h'] = df_features[col].shift(lag)

    precip_24h_ahead = df_features[target_col].shift(-24)
    df_features['target_chove'] = (precip_24h_ahead > 0.0).astype(int)
    
    df_features = df_features.drop(columns=df.columns, errors='ignore')
    
    return df_features

# Execução do Pipeline de Classificação (Para garantir que df_combined exista)
df_features_clf = create_classification_features(df_combined)
# ----------------------------------------------------------------------

def train_and_evaluate_classifier_optimized(df_features, test_size=0.2):
    """
    Prepara, treina e avalia o modelo de Classificação com Grid Search focado no Recall (detecção de Chuva).
    """
    df_clean = df_features.dropna(subset=['target_chove'])
    
    X = df_clean.drop('target_chove', axis=1)
    Y = df_clean['target_chove']

    split_point = int(len(df_clean) * (1 - test_size))
    
    X_train_full = X.iloc[:split_point]
    X_test_full = X.iloc[split_point:]
    Y_train = Y.iloc[:split_point]
    Y_test = Y.iloc[split_point:]

    # Pipeline: Pré-processamento, SMOTE e Classificador
    pipeline = ImbPipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42, sampling_strategy='auto')),
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    # 1. Definindo os Hiperparâmetros para Teste
    param_grid = {
        'classifier__n_estimators': [50, 100], 
        'classifier__max_depth': [10, 20, None],
        'classifier__min_samples_split': [5, 10]
    }
    
    # 2. Definindo a Métrica Foco: Maximizar o Recall da Classe 1 (Chuva)
    # make_scorer(recall_score) com pos_label=1 foca em reduzir False Negatives!
    scorer_recall_chove = make_scorer(recall_score, pos_label=1)

    # 3. Geração do Código de Otimização (Grid Search)
    grid_search = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=3, 
        scoring=scorer_recall_chove, # Usando o Recall da Chuva como métrica de otimização!
        verbose=2,
        n_jobs=-1
    )

    print("Iniciando OTIMIZAÇÃO (Grid Search) focada no Recall (detecção de Chuva)...")
    grid_search.fit(X_train_full, Y_train)
    print("Otimização concluída.")
    
    best_model = grid_search.best_estimator_
    Y_pred = best_model.predict(X_test_full)

    # Avaliação
    accuracy = accuracy_score(Y_test, Y_pred)
    f1 = f1_score(Y_test, Y_pred, average='weighted')

    print("\n--- Resultados Otimizados (Grid Search) ---")
    print(f"Melhor Parâmetro (foco no Recall): {grid_search.best_params_}")
    print(f"Acurácia (Accuracy Score): {accuracy:.4f}")
    print(f"Métrica F1 (F1 Score - Weighted): {f1:.4f}")
    print("------------------------------------------")
    print("\nRelatório de Classificação Detalhado (Otimizado):\n")
    print(classification_report(Y_test, Y_pred))

    cm = confusion_matrix(Y_test, Y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Não Chove (0)', 'Chove (1)'], 
                yticklabels=['Não Chove (0)', 'Chove (1)'])
    plt.title(f'Matriz de Confusão Otimizada (Accuracy: {accuracy:.2f})')
    plt.ylabel('Valores Reais')
    plt.xlabel('Valores Previstos')
    plt.savefig('matriz_confusao_classificacao_otimizada.png')
    print("Matriz de Confusão salva como 'matriz_confusao_classificacao_otimizada.png'")
    
    return best_model, accuracy, f1

# Execução do Pipeline Otimizado
model_clf_opt, acc_clf_opt, f1_clf_opt = train_and_evaluate_classifier_optimized(df_features_clf)

# Salvamento do modelo OTIMIZADO
joblib.dump(model_clf_opt, 'modelo_classificacao.pkl')
print(f"\n[SUCESSO] Modelo OTIMIZADO salvo como 'modelo_classificacao.pkl' para uso da API.")