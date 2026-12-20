"""Run with uvicorn search.api:create_app --factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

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

    @app.post("/search", response_model_exclude_none=True)
    def search(request: Request) -> Response:
        result, _ = app.state.engine.search(request, mode)
        log.info(
            "search mode=%s results=%d ms=%.3f",
            result.mode,
            len(result.results),
            result.latency_ms,
        )
        return result

    return app
