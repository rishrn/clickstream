from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.app.predictor import DEFAULT_CHANGES, Predictor


class PredictRequest(BaseModel):
    price_usd: float = Field(gt=0, le=100_000)
    category: str


class WhatIfRequest(PredictRequest):
    changes_pct: list[float] = Field(default_factory=lambda: list(DEFAULT_CHANGES),
                                     min_length=1, max_length=25)


def create_app(predictor=None):
    app = FastAPI(
        title="Product conversion API",
        description="Estimates the chance that a viewed product is added to the cart.",
        version="1.0.0",
    )
    holder = {"predictor": predictor}

    def get_predictor():
        if holder["predictor"] is None:
            holder["predictor"] = Predictor()
        return holder["predictor"]

    @app.get("/health")
    def health():
        get_predictor()
        return {"status": "ok"}

    @app.get("/model")
    def model_info():
        return get_predictor().info()

    @app.post("/predict")
    def predict(request: PredictRequest):
        try:
            return get_predictor().predict(request.price_usd, request.category)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

    @app.post("/what-if")
    def what_if(request: WhatIfRequest):
        try:
            return {
                "category": request.category,
                "base_price_usd": request.price_usd,
                "results": get_predictor().what_if(
                    request.price_usd, request.category, request.changes_pct),
            }
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

    return app


app = create_app()
