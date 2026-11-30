from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class CreditoInput(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Idade do cliente em anos")
    person_income: float = Field(..., gt=0, description="Renda anual do cliente")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"] = Field(
        ..., description="Situação de moradia"
    )
    person_emp_length: Optional[float] = Field(
        None, ge=0, le=60, description="Tempo de emprego em anos (opcional)"
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ] = Field(..., description="Finalidade do empréstimo")
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Classificação (grau) de risco do empréstimo"
    )
    loan_amnt: float = Field(..., gt=0, description="Valor solicitado do empréstimo")
    loan_int_rate: Optional[float] = Field(
        None, ge=0, le=100, description="Taxa de juros anual em % (opcional)"
    )
    loan_percent_income: float = Field(
        ..., ge=0, le=1, description="Razão empréstimo/renda (ex.: 0.25 para 25%)"
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(
        ..., description="Histórico prévio de inadimplência (Y = Sim, N = Não)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, description="Tempo de histórico de crédito em anos"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "person_age": 25,
                "person_income": 45000,
                "person_home_ownership": "RENT",
                "person_emp_length": 3.0,
                "loan_intent": "MEDICAL",
                "loan_grade": "D",
                "loan_amnt": 15000,
                "loan_int_rate": 15.5,
                "loan_percent_income": 0.33,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 4,
            }
        }
    )


class CreditoOutput(BaseModel):
    probabilidade_inadimplencia: float = Field(
        ..., description="Probabilidade estimada de inadimplência (0 a 1)"
    )
    comprometimento_renda_pct: float = Field(
        ..., description="Feature calculada: (loan_amnt / person_income) * 100"
    )
    threshold_utilizado: float = Field(
        ..., description="Ponto de corte calibrado financeiramente"
    )
    previsao_inadimplencia: int = Field(
        ..., description="0 = Bom Pagador | 1 = Risco de Inadimplência"
    )
    classificacao_risco: str = Field(..., description="Faixa de risco do cliente")
    acao_recomendada: str = Field(..., description="Decisão sugerida para o banco")


class HealthOutput(BaseModel):
    status: str
    modelo_carregado: bool
    modelo: str
    threshold: float