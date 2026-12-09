# deteccao-fraude-cartao-credito
Desafio de código - Bootcamp Bradesco
# Detecção de Fraudes em Cartão de Crédito

Projeto de Machine Learning voltado à identificação de transações fraudulentas em um cenário altamente desbalanceado, abrangendo desde a preparação dos dados até a explicabilidade das decisões do modelo.

## 1. O Problema e o Desbalanceamento
A base contém transações reais realizadas com cartões de crédito, onde **99,83%** são operações legítimas (`Class = 0`) e apenas **0,17%** são fraudes (`Class = 1`).
* **Por que a acurácia engana:** Um modelo ingênuo que classifica todas as transações como normais atinge 99,83% de acurácia, mas falha completamente no objetivo do negócio.
* **Métricas priorizadas:** O foco da avaliação foi direcionado para a classe minoritária (`1`), analisando **Recall** (capacidade de capturar fraudes reais), **Precisão** (confiabilidade dos alertas gerados) e **F1-Score** (equilíbrio entre ambas), além da **Curva Precision-Recall (PR-AUC)**.

## 2. Preparação dos Dados
* **Carregamento direto:** Leitura via URL externa para garantir reprodutibilidade sem ultrapassar o limite de 100 MB do GitHub.
* **Transformação de escala:** Aplicação de `np.log1p` na variável `Amount` para reduzir a assimetria de valores extremos, seguida de padronização com `StandardScaler`.
* **Divisão estratificada:** Separação entre treino (80%) e teste (20%) utilizando `stratify=y` para manter a proporção original de 0,17% de fraudes em ambos os conjuntos.
* **Prevenção de vazamento (Data Leakage):** Encapsulamento do `StandardScaler` e do classificador dentro de um `Pipeline` do scikit-learn.

## 3. Comparação entre Modelos (Classe Fraude)
Para lidar com o desbalanceamento durante o treino, foram aplicados pesos inversamente proporcionais às classes (`class_weight='balanced'` e `scale_pos_weight`):

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | [Preencher] | [Preencher] | [Preencher] |
| **Random Forest (Balanced)** | [Preencher] | [Preencher] | [Preencher] |
| **XGBoost** | [Preencher] | [Preencher] | [Preencher] |
| **XGBoost Tunado (Threshold 0.3)** | [Preencher] | [Preencher] | [Preencher] |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
* **Ajuste de Threshold:** A redução do limiar de probabilidade de `0.5` para `0.3` elevou o Recall de `[valor antes]` para `[valor depois]`, priorizando a retenção de fraudes reais mesmo com um aumento controlado nos falsos positivos.
* **O que o SHAP mostrou:** As variáveis anonimizadas **[ex: V14, V17, V12 e V10]** exerceram o maior impacto nas predições. Valores fortemente negativos em `V14` e `V17` empurraram a probabilidade da transação para a classe fraude.

## 5. Evoluções Implementadas em Relação ao Baseline
* [Descreva aqui o que você adicionou ou modificou — por exemplo: criação da feature de hora do dia a partir de `Time`, teste com `SMOTE` ou análise de custo financeiro dos erros].

## Como Executar
1. Abra o arquivo `.ipynb` presente neste repositório diretamente no **Google Colab**.
2. Execute todas as células sequencialmente (`Ambiente de execução > Executar tudo`). A base de dados será carregada automaticamente via link remoto.
