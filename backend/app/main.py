"""FastAPI application entry point:  uvicorn app.main:app --reload"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .api import router

app = FastAPI(
    title="Vigyantra Emotion API",
    version="1.0.0",
    description="Multimodal emotion detection from face, voice and text. "
                "Nothing is stored: uploads are processed in memory and discarded.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(router)
