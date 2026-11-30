# Previsão de Risco de Crédito (Machine Learning + FastAPI)

Solução preditiva ponta a ponta para análise de risco de crédito (Opção A), cobrindo desde a Análise Exploratória de Dados (EDA) e limpeza estatística até a construção de um `Pipeline` sem vazamento de dados (*Zero Data Leakage*), calibração financeira de *threshold* e disponibilização em produção via API REST com **FastAPI**.

---

## 1. Contexto e Objetivo de Negócio

Uma instituição financeira precisa prever se um cliente solicitante de empréstimo se tornará inadimplente (`loan_status = 1`) ou honrará o pagamento em dia (`loan_status = 0`).

No setor de crédito, os erros do modelo têm impactos financeiros altamente assimétricos:
* **Falso Negativo (FN — Aprovar crédito para um mau pagador):** erro mais crítico, gera perda direta do capital emprestado (perda média estimada em **5.000** por contrato inadimplente).
* **Falso Positivo (FP — Recusar crédito para um bom pagador):** custo de oportunidade pela perda de juros/spread (estimado em **1.000** por cliente).

O objetivo é maximizar a proteção financeira do banco equilibrando a detecção de inadimplentes (*Recall*) sem inviabilizar a operação com recusas excessivas (*Precision*).

---

## 2. Principais Descobertas da EDA e Limpeza

A base original (`data/credit_risk_dataset.csv`) contém **32.581 registros e 12 colunas** (8 numéricas e 4 categóricas):

* **Desbalanceamento do alvo (`loan_status`):** **78,18%** bons pagadores (`25.473`) contra **21,82%** inadimplentes (`7.108`), exigindo balanceamento exclusivo no conjunto de treino (`class_weight="balanced"`).
* **Duplicadas:** removidos **165 registros idênticos**, evitando viés e vazamento entre treino e teste.
* **Outliers e erros de domínio:** detectados registros fisicamente impossíveis — **5 clientes com idade > 100 anos** (máximo de 144 anos) e **2 clientes com tempo de emprego > 60 anos** (máximo de 123 anos). Esses 7 erros foram removidos de forma determinística, resultando em **32.409 registros válidos**. Extremos legítimos de renda (`person_income`) e valor do empréstimo (`loan_amnt`) foram preservados por conterem sinal real de negócio.
* **Valores nulos (Zero Data Leakage):** identificados apenas em `person_emp_length` (`2,75%`, forte assimetria com `skew = 2.62`) e `loan_int_rate` (`9,56%`, `skew = 0.21`). Os nulos foram mantidos intactos até o `train_test_split` estratificado (`test_size=0.20`) e imputados pela **mediana** estritamente dentro do `Pipeline` ajustado em `X_train`.

### Dicionário de Dados Atualizado

| Variável | Tipo | Descrição |
| :--- | :--- | :--- |
| `person_age` | Numérica | Idade do cliente (anos) |
| `person_income` | Numérica | Renda anual informada pelo cliente |
| `person_home_ownership` | Categórica | Situação de moradia (`RENT`, `OWN`, `MORTGAGE`, `OTHER`) |
| `person_emp_length` | Numérica | Tempo de emprego profissional (anos) |
| `loan_intent` | Categórica | Finalidade do empréstimo (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION`) |
| `loan_grade` | Categórica | Grau de risco atribuído ao crédito (`A` a `G`) |
| `loan_amnt` | Numérica | Valor solicitado do empréstimo |
| `loan_int_rate` | Numérica | Taxa de juros anual (%) |
| `loan_percent_income` | Numérica | Razão empréstimo/renda original da base (0 a 1) |
| `cb_person_default_on_file` | Categórica | Histórico prévio de inadimplência (`Y` ou `N`) |
| `cb_person_cred_hist_length` | Numérica | Tempo de histórico de crédito (anos) |
| `comprometimento_renda` *(Nova Feature)* | Numérica | Percentual da renda comprometido pelo empréstimo: `(loan_amnt / person_income) * 100`, encapsulada em `src/features.py` com proteção contra nulos e divisão por zero |
| `loan_status` *(Alvo)* | Binária | `0` = Bom Pagador \| `1` = Inadimplente |

---

## 3. Modelagem, Diagnóstico de Overfitting e Veredito Final

Foram comparadas duas famílias de algoritmos encapsuladas em `ColumnTransformer` + `Pipeline` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(handle_unknown="ignore")`), variando 5 hiperparâmetros de complexidade em cada uma:

| Família | Melhor Configuração | F1 Treino | F1 Teste | Recall Teste | ROC-AUC Teste | Gap F1 (Treino - Teste) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística | `C = 10.0` | 0.6521 | 0.6495 | 0.7927 | 0.8811 | 0.0026 |
| **Random Forest (Campeão)** | **`max_depth = 10`** | **0.8196** | **0.7874** | **0.7638** | **0.9296** | **0.0322** |
| Random Forest *(Overfitting)* | `max_depth = 15` | 0.9336 | 0.8155 | 0.7574 | 0.9368 | 0.1181 |
| Random Forest *(Overfitting Severo)* | `max_depth = 25` | 0.9996 | 0.8215 | 0.7560 | 0.9366 | 0.1782 |

* **Diagnóstico de Overfitting:** A Regressão Logística não sofreu *overfitting*, mas apresentou *underfitting* estrutural por não modelar relações não lineares. No Random Forest, o ponto ideal de generalização ocorreu em **`max_depth = 10`** (`Gap F1 = 0.0322`); a partir de `max_depth = 15` e `25`, o modelo passou a decorar o treino (`F1 Treino = 0.9996`), abrindo forte descolamento em relação ao teste sem ganho de generalização.
* **Avaliação Financeira e Calibração de Threshold:** Com o custo de `FN = 5.000` e `FP = 1.000`, a Regressão Logística gerou custo estimado de **2.376.000** (`906 FP` e `294 FN`), enquanto o Random Forest com *threshold* padrão (`0.50`) reduziu para **1.925.000** (`250 FP` e `335 FN`). Ao calibrar o *threshold* do Random Forest para **`0.40`**, o *Recall* de inadimplentes subiu para **81,24%** (barrando 69 calotes extras; `266 FN` e `495 FP`), atingindo o menor custo financeiro da curva: **1.825.000** (economia de **100.000** sobre o corte padrão e **551.000** sobre a Regressão Logística).

**Modelo escolhido para produção:** `RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced")` + `Pipeline` completo + `threshold = 0.40`, serializado em `models/credit_risk_pipeline.joblib`.

---

## 4. Estrutura do Repositório

```text
├── app/
│   ├── __init__.py
│   ├── main.py                      # Endpoints FastAPI (GET /health e POST /predict)
│   └── schemas.py                   # Contratos Pydantic de entrada e saída
├── data/
│   ├── credit_risk_dataset.csv      # Base bruta (Opção A)
│   └── credit_risk_clean.csv        # Base sem duplicadas e sem erros impossíveis
├── models/
│   └── credit_risk_pipeline.joblib  # Pipeline campeão + threshold calibrado
├── notebooks/
│   ├── 01_eda_limpeza.ipynb         # Fases 1 e 2 (EDA e Data Prep)
│   └── 02_modelagem_avaliacao.ipynb # Fases 3 a 6 (Features, Pipeline, Modelagem e Threshold)
├── src/
│   ├── __init__.py
│   └── features.py                  # Função reutilizável comprometimento_renda
├── requirements.txt                 # Dependências do projeto
└── README.md
```

---

## 5. Como Executar a API Localmente

1. **Clone o repositório e acesse a pasta:**
   ```bash
   git clone https://github.com/julio-cf/SCTEC-Aperfeicoar.git
   cd SCTEC-Aperfeicoar
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Inicie o servidor FastAPI com Uvicorn:**
   ```bash
   python3 -m uvicorn app.main:app --reload
   ```

4. **Acesse a documentação interativa (Swagger UI):**
   Abra no navegador: `http://127.0.0.1:8000/docs`

### Endpoints Disponíveis
* **`GET /health`:** verifica se a API está ativa, se o artefato `.joblib` foi carregado e exibe o *threshold* configurado.
* **`POST /predict`:** recebe os dados cadastrais do cliente em JSON, calcula automaticamente `comprometimento_renda` via `src/features.py` e retorna probabilidade de inadimplência, classificação de risco e ação recomendada.