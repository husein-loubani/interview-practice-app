"""
The server behind the web app: `uv run interview-api`, or with `--developer` for the labs.

Development docs of the API are at /docs while the server runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable
from typing import Annotated

import pandas as pd
import psycopg
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from interview_practice import config
from interview_practice.api import coaches, developer, interviews
from interview_practice.api.services import Services, services
from interview_practice.api.store import ConflictError, InterviewGoneError

logger = logging.getLogger(__name__)
Shared = Annotated[Services, Depends(services)]
NO_DATABASE = "The database is not running. Start it with: docker compose up -d"


def _listed(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


def options(shared: Shared) -> dict:
    """What the setup page offers, and which parts of the app are running."""
    backend = shared.backend
    return {
        "tracks": config.TRACKS,
        "levels": config.LEVEL_LABELS,
        "personas": config.PERSONAS,
        "answer_lengths": config.ANSWER_LENGTHS,
        "question_count": config.QUESTION_COUNT_RANGE,
        "defaults": {
            "track": config.DEFAULT_TRACK,
            "difficulty": "medium",
            "persona": "neutral",
            "answer_length": "concise",
            "num_questions": config.DEFAULT_QUESTIONS,
            "job_title": config.DEFAULT_JOB_TITLE,
        },
        "limits": {
            "answer": config.MAX_ANSWER_CHARS,
            "job_ad": config.MAX_JOB_AD_CHARS,
            "cv": config.MAX_CV_CHARS,
            "short": config.MAX_SHORT_FIELD_CHARS,
        },
        "developer": shared.developer,
        "status": {
            "key": backend.has_openrouter_key,
            "models": config.DEFAULT_MODEL in backend.catalog,
            "memory": shared.memory.available,
        },
    }


def results() -> dict:
    """Every tracked result table, as written by the evaluation."""
    return {
        path.stem: json.loads(pd.read_csv(path).to_json(orient="records"))
        for path in sorted(config.PROCESSED_DIR.glob("*.csv"))
    }


def _plain_error(status: int) -> Callable:
    async def handler(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": error.user_message}, status_code=status)

    return handler


async def _invalid(_: Request, error: RequestValidationError) -> JSONResponse:
    """Which field is wrong and why, without repeating the text back into any log."""
    problems = [
        {"field": ".".join(str(part) for part in item["loc"][1:]), "problem": item["msg"]}
        for item in error.errors()
    ]
    first = problems[0]
    return JSONResponse(
        {"detail": f"{first['field']}: {first['problem']}", "problems": problems}, status_code=422
    )


async def _no_database(_: Request, error: Exception) -> JSONResponse:
    logger.warning("The database did not answer: %s", type(error).__name__)
    return JSONResponse({"detail": NO_DATABASE}, status_code=503)


def create_app(shared: Services | None = None) -> FastAPI:
    app = FastAPI(title="Interview practice")
    app.state.services = shared or Services()
    origins = _listed(config.ALLOWED_ORIGINS_ENV)
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
        )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=_listed(config.ALLOWED_HOSTS_ENV, config.DEFAULT_ALLOWED_HOSTS),
    )
    app.add_exception_handler(InterviewGoneError, _plain_error(410))
    app.add_exception_handler(ConflictError, _plain_error(409))
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(psycopg.Error, _no_database)
    app.add_api_route("/api/options", options)
    app.add_api_route("/api/results", results)
    for module in (interviews, coaches, developer):
        app.include_router(module.router)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the interview practice API.")
    parser.add_argument("--developer", action="store_true", help="turn on the developer pages")
    parser.add_argument("--host", default=config.API_HOST)
    parser.add_argument("--port", type=int, default=config.API_PORT)
    arguments = parser.parse_args()
    if arguments.developer:
        os.environ[config.DEVELOPER_ENV] = "1"
    uvicorn.run(create_app(), host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
