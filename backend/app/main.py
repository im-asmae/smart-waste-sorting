
from fastapi import FastAPI
from backend.app.routes.prediction import router as prediction_router
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(
    title="Smart Waste Sorting API",
    description="AI-powered waste classification API",
    version="1.0.0"
)
Instrumentator().instrument(app).expose(app)


@app.get("/")
def root():
    return {
        "message": "Smart Waste Sorting API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


app.include_router(prediction_router, tags=["Prediction"])
