from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.core.config import get_settings
from src.app.main import create_app
from src.app.services import tasks_service


def _build_client() -> TestClient:
    os.environ.setdefault("GROQ_API_KEY", "test-groq-api-key")
    get_settings.cache_clear()
    app = create_app()
    return TestClient(app)


def test_tasks_crud_status_codes_and_json_serialization() -> None:
    client = _build_client()
    tasks_service._tasks.clear()
    tasks_service._next_task_id = 1

    response = client.get("/tasks")
    assert response.status_code == 200
    assert response.json() == []

    response = client.post("/tasks", json={"title": "comprar pan"})
    assert response.status_code == 201
    created_first = response.json()
    assert created_first == {"id": 1, "title": "comprar pan", "done": False}

    response = client.post("/tasks", json={"title": "pasear al perro", "done": False})
    assert response.status_code == 201
    created_second = response.json()
    assert created_second == {"id": 2, "title": "pasear al perro", "done": False}

    response = client.put("/tasks/1", json={"title": "comprar pan integral", "done": True})
    assert response.status_code == 200
    assert response.json() == {"id": 1, "title": "comprar pan integral", "done": True}

    response = client.patch("/tasks/2", json={"done": True})
    assert response.status_code == 200
    assert response.json() == {"id": 2, "title": "pasear al perro", "done": True}

    response = client.delete("/tasks/1")
    assert response.status_code == 200
    assert response.json() == {"status": "deleted"}

    response = client.get("/tasks")
    assert response.status_code == 200
    assert response.json() == [{"id": 2, "title": "pasear al perro", "done": True}]


def test_tasks_not_found_uses_http_404() -> None:
    client = _build_client()
    tasks_service._tasks.clear()
    tasks_service._next_task_id = 1

    response = client.patch("/tasks/999", json={"done": True})
    assert response.status_code == 404
    assert response.json()["detail"] == "Task with id 999 was not found."


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Choice:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _Completion:
    def __init__(self, content: str) -> None:
        self.choices = [_Choice(content)]


class _CompletionsSpy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _Completion:
        self.calls.append(kwargs)
        user_text = kwargs["messages"][1]["content"]

        routing_by_input = {
            "add buy milk": '{"endpoint":"/tasks","method":"POST","params":{"title":"buy milk"}}',
            "agrega comprar pan": '{"endpoint":"/tasks","method":"POST","params":{"title":"comprar pan"}}',
            "elimina la tarea 3": '{"endpoint":"/tasks/3","method":"DELETE","params":{"task_id":3}}',
        }
        return _Completion(routing_by_input.get(user_text, '{"endpoint":"/tasks","method":"GET","params":{}}'))


class _ChatSpy:
    def __init__(self, completions_spy: _CompletionsSpy) -> None:
        self.completions = completions_spy


class _GroqSpy:
    latest: "_GroqSpy | None" = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.completions_spy = _CompletionsSpy()
        self.chat = _ChatSpy(self.completions_spy)
        _GroqSpy.latest = self


def test_instruction_endpoint_calls_groq_and_returns_structured_json() -> None:
    client = _build_client()

    with patch("src.app.services.instruction_service.Groq", _GroqSpy):
        response = client.post("/instruction", json={"transcription": "add buy milk"})

    assert response.status_code == 200
    assert response.json() == {
        "endpoint": "/tasks",
        "method": "POST",
        "params": {"title": "buy milk"},
    }

    assert _GroqSpy.latest is not None
    assert len(_GroqSpy.latest.completions_spy.calls) == 1
    call = _GroqSpy.latest.completions_spy.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["temperature"] == 0

    system_prompt = call["messages"][0]["content"]
    assert "STRICT JSON with keys: endpoint, method, params" in system_prompt
    assert "Allowed methods: GET, POST, PUT, PATCH, DELETE" in system_prompt
    assert "Return only valid JSON and no extra text." in system_prompt


def test_instruction_prompt_handles_spanish_and_english_inputs() -> None:
    client = _build_client()

    with patch("src.app.services.instruction_service.Groq", _GroqSpy):
        english = client.post("/instruction", json={"transcription": "add buy milk"})
        spanish = client.post("/instruction", json={"transcription": "agrega comprar pan"})
        delete_spanish = client.post("/instruction", json={"transcription": "elimina la tarea 3"})

    assert english.status_code == 200
    assert english.json() == {
        "endpoint": "/tasks",
        "method": "POST",
        "params": {"title": "buy milk"},
    }

    assert spanish.status_code == 200
    assert spanish.json() == {
        "endpoint": "/tasks",
        "method": "POST",
        "params": {"title": "comprar pan"},
    }

    assert delete_spanish.status_code == 200
    assert delete_spanish.json() == {
        "endpoint": "/tasks/3",
        "method": "DELETE",
        "params": {"task_id": 3},
    }
