"""FastAPI application."""

from fastapi import FastAPI

from recsys.api.routes import auth, forward, history, info, models, stats

app = FastAPI(title="RecSys API")
app.include_router(info.router)
app.include_router(forward.router)
app.include_router(models.router)
app.include_router(history.router)
app.include_router(stats.router)
app.include_router(auth.router)
