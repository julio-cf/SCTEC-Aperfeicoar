from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CreditoInput, CreditoOutput, HealthOutput
from src.features import adicionar_features

CAMINHO_MODELO = Path(__file__).resolve().parent.parent / "models" / "credit_risk_pipeline.joblib"
estado_modelo: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not CAMINHO_MODELO.exists():
        raise RuntimeError(f"Artefato do modelo não encontrado em: {CAMINHO_MODELO}")
    estado_modelo["artefato"] = joblib.load(CAMINHO_MODELO)
    yield
    estado_modelo.clear()


app = FastAPI(
    title="API de Previsão de Risco de Crédito",
    description="Microsserviço para previsão de inadimplência (Opção A) com Pipeline anti-leakage e threshold financeiro calibrado.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthOutput, tags=["Monitoramento"])
def health_check():
    artefato = estado_modelo.get("artefato")
    if artefato is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")

    return HealthOutput(
        status="ok",
        modelo_carregado=True,
        modelo=artefato.get("modelo", "desconhecido"),
        threshold=float(artefato["threshold"]),
    )


@app.post("/predict", response_model=CreditoOutput, tags=["Predição"])
def predict_credit_risk(dados: CreditoInput):
    artefato = estado_modelo.get("artefato")
    if artefato is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")

    pipeline = artefato["pipeline"]
    threshold = float(artefato["threshold"])

    # Converte entrada para DataFrame e aplica a função reutilizável de Feature Engineering
    df_entrada = pd.DataFrame([dados.model_dump()])
    df_entrada = adicionar_features(df_entrada)

    probabilidade = float(pipeline.predict_proba(df_entrada)[0, 1])
    comprometimento = float(df_entrada["comprometimento_renda"].iloc[0])
    previsao = int(probabilidade >= threshold)

    if probabilidade >= threshold:
        risco = "Alto Risco"
        acao = "Recusar crédito (ou exigir garantia real/fiador)"
    elif probabilidade >= 0.25:
        risco = "Risco Moderado"
        acao = "Aprovar com revisão manual e limite controlado"
    else:
        risco = "Baixo Risco"
        acao = "Aprovar crédito nas condições padrão"

    return CreditoOutput(
        probabilidade_inadimplencia=round(probabilidade, 4),
        comprometimento_renda_pct=round(comprometimento, 2),
        threshold_utilizado=threshold,
        previsao_inadimplencia=previsao,
        classificacao_risco=risco,
        acao_recomendada=acao,
    )