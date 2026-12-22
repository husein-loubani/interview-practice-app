import json

import pytest
from fastapi.testclient import TestClient

from interview_practice.api.app import create_app
from interview_practice.api.services import Services
from tests.conftest import FakeBackend

NO_DATABASE = "postgresql://nobody@localhost:1/none"


class Always:
    """A backend source that hands out one scripted backend."""

    def __init__(self, backend):
        self.backend = backend

    def get(self):
        return self.backend


class Api:
    """The app with a scripted backend, and the streamed requests read to their end."""

    def __init__(self, backend, *, developer=False, database_url=NO_DATABASE):
        self.backend = backend
        self.services = Services(
            private=Always(backend),
            saved=Always(backend),
            database_url=database_url,
            developer=developer,
        )
        self.http = TestClient(create_app(self.services), base_url="http://localhost")

    def events(self, path, body=None):
        response = self.http.post(path, json=body)
        assert response.status_code == 200, response.text
        return [json.loads(line) for line in response.text.splitlines() if line]

    def run(self, path, body=None):
        last = self.events(path, body)[-1]
        assert last["event"] == "result", last
        return last["data"]


@pytest.fixture
def make_api(catalog):
    def make(responses=(), decisions=(), **options):
        return Api(FakeBackend(responses, catalog, decisions=decisions), **options)

    return make
