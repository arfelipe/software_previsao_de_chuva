# 🌧️ Projeto: Sistema de Previsão de Chuva em Belo Horizonte (Desenvolvimento 100% IA)

Este repositório contém o código de um sistema de alerta de chuva em tempo real, desenvolvido como estudo de caso para demonstrar o uso exclusivo de plataformas de Inteligência Artificial (LLMs e Copilots) em todo o ciclo de vida do desenvolvimento de software (SDLC).

O sistema prevê a **probabilidade de chuva** com 24 horas de antecedência para a estação **Belo Horizonte - Pampulha (MG)**.

## 🚀 Arquitetura do Software (Gerada por IA)

O software é estruturado em três camadas, todas com código gerado por IA:

| Camada | Tecnologia Principal | Função |
| :--- | :--- | :--- |
| **Frontend** | Streamlit (Python) | Interface de Usuário (Dashboard) e envio de requisições de predição. |
| **Backend** | FastAPI (Python) | API RESTful que carrega o modelo de ML e fornece o *endpoint* `/predict/`. |
| **Modelo de ML** | Random Forest Classifier | Algoritmo otimizado para **segurança (Recall)**, responsável pela previsão binária de chuva (Chove/Não Chove). |

## 🛠️ Metodologia e Otimização (O Foco da IA)

A experiência demonstrou a capacidade de **iteração rápida** da IA para corrigir falhas críticas no modelo:

1.  **Geração Inicial:** A IA gerou modelos de **Regressão** que falharam nos testes (R² negativo), exigindo correção humana.
2.  **Otimização Crítica:** Após a falha inicial, a IA foi instruída a mudar para um problema de **Classificação** e, posteriormente, a usar **Grid Search** focado no **Recall (Segurança)**.
3.  **Resultado:** O modelo final corrigiu a falha crítica, reduzindo os *False Negatives* (erros de não alertar sobre chuva) de **59 para apenas 5**, provando a eficácia da IA sob supervisão.

## ⚙️ Como Rodar o Software (Localmente)

Para executar o software completo em sua máquina, você precisa das seguintes bibliotecas e seguir a ordem correta de execução.

### Pré-requisitos

Certifique-se de ter o Python 3.9+ e as seguintes bibliotecas instaladas (o `modelo_classificacao.py` depende de todas elas):

```bash
pip install pandas scikit-learn matplotlib seaborn joblib fastapi uvicorn pydantic requests imbalanced-learn streamlit
