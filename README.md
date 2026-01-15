# Titanic Survival Prediction (Kaggle)

Projeto de classificação binária no dataset **Titanic (Kaggle)** com foco em **feature engineering** e modelo **XGBoost** para prever se um passageiro sobreviveu (`Survived = 1`) ou não (`Survived = 0`).

---

## Contexto do problema

O naufrágio do RMS Titanic é um dos casos mais conhecidos de desastre marítimo. O objetivo do desafio é, dado um conjunto de atributos dos passageiros (classe, sexo, idade, preço da passagem, cabine, porto de embarque, etc.), **prever a sobrevivência**.

- Tipo de problema: **Classificação binária**
- Variável-alvo: `Survived` (0/1)
- Dados: `train.csv` (com `Survived`) e `test.csv` (sem `Survived`, para submissão no Kaggle)

---

## Métricas usadas

- **Accuracy**: proporção total de acertos.
- **ROC-AUC**: capacidade do modelo de ranquear corretamente sobreviventes acima de não sobreviventes (independente de threshold).
- **F1-score**: equilíbrio entre precisão e recall para a classe positiva (`Survived=1`).

---

## Pipeline de preparação + Feature Engineering

### 1) Tratamento de valores faltantes

**Cabin**
- `Cabin` nula é preenchida com `"Missing"`.
- Em seguida, a cabine vira apenas o **deck** (primeira letra): `Deck = Cabin[0]`.
- A coluna original `Cabin` é removida.

**Embarked**
- Linhas com `Embarked` nulo são removidas (baixa incidência no Titanic).

**Age**
- A imputação é feita **após o split**, usando a média do `Age` no conjunto de treino:
  - `Age` faltante no treino recebe `mean(Age_train)`
  - `Age` faltante no teste recebe **a mesma média do treino** (para evitar “olhar” o teste)

---

### 2) Extração de informações da coluna `Name`

A coluna `Name` carrega padrões sociais relevantes (títulos, tamanho do nome etc.). Foram criadas as seguintes features:

- **Title**: título extraído do nome (ex.: `Mr`, `Mrs`, `Miss`, `Master`, etc.)
- **NameTokens**: número de palavras no nome
- **NameLength**: comprimento do texto do nome
- **Flags derivadas do Title**:
  - `IsChild` = 1 se `Title == "Master"`
  - `IsMarriedWoman` = 1 se `Title == "Mrs"`
  - `IsMarriedMan` = 1 se `Title == "Mr"`

Após criar as features, a coluna `Name` é removida.

---

### 3) Tratamento de valores raros (infrequentes)

Objetivo: reduzir ruído e evitar “memorizar” categorias que aparecem poucas vezes.

- **Ticket**:
  - Tickets com frequência `< 2` são agrupados na categoria `"Rare"`.

- **Fare**:
  - Valores de `Fare` com frequência `< 2` são agrupados em `"Rare"` para permitir encoding categórico (via target encoding).

---

### 4) Conversão de variáveis categóricas em numéricas

Foram usadas duas estratégias:

**(A) One-Hot Encoding**
Aplicado em colunas categóricas com baixa cardinalidade / flags:

- `Sex`
- `Deck`
- `Embarked`
- `IsChild`, `IsMarriedWoman`, `IsMarriedMan`

**(B) Target Encoding**
Aplicado em colunas com maior cardinalidade / úteis para agregação estatística do alvo:

- `Ticket`
- `Fare`
- `Title`

O target encoding é ajustado **somente no treino** (`fit_transform` usando `y_train`) e aplicado no teste com `transform`.

---

## Modelo

### XGBoost (XGBClassifier)

Modelo final: **XGBoost** com regularização e profundidade limitada (para generalização em dataset pequeno).

Principais hiperparâmetros:

- `n_estimators = 800`
- `learning_rate = 0.03`
- `max_depth = 3`
- `min_child_weight = 15`
- `subsample = 0.8`
- `colsample_bytree = 0.8`
- `reg_alpha = 0.5` (L1)
- `reg_lambda = 5.0` (L2)
- `gamma = 0.1`
- `random_state = 42`

---

## Validação

- Split **estratificado** (preserva a proporção de sobreviventes):
  - `train_test_split(test_size=0.2, stratify=y, random_state=42)`

Resultados reportados (média em 5 variações de split/cross-validation):

- **Accuracy**: 0.8124  
- **ROC-AUC**: 0.8729  
- **F1-score**: 0.7426  

---

## Como executar

### Dependências
- Python 3.10+
- `pandas`, `numpy`, `matplotlib`
- `scikit-learn`
- `xgboost`
- `category_encoders`

Instalação (exemplo):
```bash
pip install pandas numpy matplotlib scikit-learn xgboost category_encoders
