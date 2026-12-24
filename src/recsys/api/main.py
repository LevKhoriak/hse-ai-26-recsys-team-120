"""FastAPI application."""

from fastapi import FastAPI

from recsys.api.routes import forward, info, models

app = FastAPI(title="RecSys API")
app.include_router(info.router)
app.include_router(forward.router)
app.include_router(models.router)
