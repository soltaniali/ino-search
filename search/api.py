"""Run with uvicorn search.api:create_app --factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import Response as HTTPResponse

from .catalog import Catalog, Request
from .engine import Engine, Response
from .ranking import Mode

log = logging.getLogger("uvicorn.error")


def create_app(engine: Engine | None = None, mode: Mode = "hybrid") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or Engine(Catalog.load())
        yield

    app = FastAPI(title="Catalog search", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        snapshot = app.state.engine
        return {
            "mode": mode if snapshot.dense is not None else "lexical",
            "model_loaded": snapshot.dense is not None,
            "products": len(snapshot.catalog.products),
            "posts": len(snapshot.catalog.posts),
        }

    @app.get("/ready")
    def ready(response: HTTPResponse) -> dict:
        status = health()
        if mode != "lexical" and not status["model_loaded"]:
            response.status_code = 503
        return status

    @app.post("/search", response_model_exclude_none=True)
    def search(request: Request) -> Response:
        result, _ = app.state.engine.search(request, mode)
        log.info(
            "search mode=%s lexical_first=%s results=%d ms=%.3f",
            result.mode,
            result.lexical_first,
            len(result.results),
            result.latency_ms,
        )
        return result

    return app
