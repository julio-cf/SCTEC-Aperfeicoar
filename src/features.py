import numpy as np
import pandas as pd


def adicionar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria a variável obrigatória 'comprometimento_renda' = (loan_amnt / person_income) * 100.
    Trata valores nulos e evita divisão por zero para uso idêntico no treino e na API.
    """
    df_out = df.copy()

    loan_amnt = pd.to_numeric(df_out["loan_amnt"], errors="coerce").fillna(0.0)
    person_income = pd.to_numeric(df_out["person_income"], errors="coerce")

    # Evita divisão por zero ou renda inválida (retorna NaN para imputação segura no Pipeline)
    df_out["comprometimento_renda"] = np.where(
        (person_income.notna()) & (person_income > 0),
        (loan_amnt / person_income) * 100.0,
        np.nan,
    )

    return df_out