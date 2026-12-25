from fastapi import FastAPI
from backend.app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="AI-powered IT Incident Investigation Platform",
)


@app.get("/")
async def root():
    return {
        "message": "Agentic RAG IT Incident Investigator API",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "environment": settings.APP_ENV,
    }
