from __future__ import annotations

import json
import re
from typing import Any

from fastapi import HTTPException, status
from groq import Groq

from src.app.core.config import get_settings
from src.app.schemas.voice import InstructionPayload, TaskCreate, TaskReplace, TaskUpdate
from src.app.services import tasks_service

_TASK_ENDPOINT_WITH_ID = re.compile(r"^/tasks/(\d+)$")
_SUPPORTED_ROOT_ENDPOINTS = {"/tasks"}
_SUPPORTED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def route_transcription(transcription: str) -> InstructionPayload:
    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key)

    try:
        completion = client.chat.completions.create(
            model=settings.groq_model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an API router. "
                        "Convert user transcription into STRICT JSON with keys: endpoint, method, params. "
                        "Allowed endpoints: /tasks or /tasks/{task_id}. "
                        "Allowed methods: GET, POST, PUT, PATCH, DELETE. "
                        "Intent policy: "
                        "Use GET only when the user is explicitly asking to list/read tasks. "
                        "Use POST when the user asks to add/create a task. "
                        "Use PATCH when the user asks to mark done/undone or partially edit a task. "
                        "Use PUT when the user asks to fully replace title+done of one task. "
                        "Use DELETE when the user asks to remove/delete one task. "
                        "Never default to GET if the user asked for create/update/delete. "
                        "Field rules: "
                        "For POST include params.title and optional params.done. "
                        "For PUT include params.task_id, params.title and params.done. "
                        "For PATCH include params.task_id and only changed fields. "
                        "For DELETE include params.task_id. "
                        "For GET use empty params. "
                        "Language: support Spanish and English equally. "
                        "Examples: "
                        "'add buy milk' -> {\"endpoint\":\"/tasks\",\"method\":\"POST\",\"params\":{\"title\":\"buy milk\"}}; "
                        "'agrega comprar pan' -> {\"endpoint\":\"/tasks\",\"method\":\"POST\",\"params\":{\"title\":\"comprar pan\"}}; "
                        "'mark task 2 done' -> {\"endpoint\":\"/tasks/2\",\"method\":\"PATCH\",\"params\":{\"task_id\":2,\"done\":true}}; "
                        "'elimina la tarea 3' -> {\"endpoint\":\"/tasks/3\",\"method\":\"DELETE\",\"params\":{\"task_id\":3}}; "
                        "'show my tasks' -> {\"endpoint\":\"/tasks\",\"method\":\"GET\",\"params\":{}}. "
                        "Return only valid JSON and no extra text."
                    ),
                },
                {
                    "role": "user",
                    "content": transcription,
                },
            ],
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq routing request failed.",
        ) from exc

    raw_content = completion.choices[0].message.content if completion.choices else None
    if not raw_content:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq returned an empty routing response.",
        )

    try:
        model_payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Groq returned invalid JSON for instruction routing.",
        ) from exc

    try:
        instruction = InstructionPayload.model_validate(model_payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Instruction payload does not match expected schema.",
        ) from exc

    instruction.method = instruction.method.upper().strip()
    instruction.endpoint = instruction.endpoint.strip()
    _validate_instruction(instruction)
    return instruction


def execute_instruction(instruction: InstructionPayload) -> Any:
    method = instruction.method.upper()
    endpoint = instruction.endpoint
    params = dict(instruction.params)

    if endpoint == "/tasks":
        if method == "GET":
            return tasks_service.list_tasks()
        if method == "POST":
            task = TaskCreate.model_validate(params)
            return tasks_service.create_task(task)

    endpoint_task_id = _extract_task_id(endpoint)
    task_id = _coerce_task_id(params.get("task_id", endpoint_task_id), endpoint_task_id)

    if method == "PUT" and endpoint_task_id is not None:
        payload_data = {
            "title": params.get("title"),
            "done": params.get("done"),
        }
        task = TaskReplace.model_validate(payload_data)
        return tasks_service.replace_task(task_id, task)

    if method == "PATCH" and endpoint_task_id is not None:
        payload_data: dict[str, Any] = {}
        if "title" in params:
            payload_data["title"] = params["title"]
        if "done" in params:
            payload_data["done"] = params["done"]
        task = TaskUpdate.model_validate(payload_data)
        return tasks_service.update_task(task_id, task)

    if method == "DELETE" and endpoint_task_id is not None:
        tasks_service.delete_task(task_id)
        return {"status": "deleted", "task_id": task_id}

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported endpoint/method combination.",
    )


def _validate_instruction(instruction: InstructionPayload) -> None:
    if instruction.method not in _SUPPORTED_METHODS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported method '{instruction.method}'.",
        )

    endpoint = instruction.endpoint
    if endpoint in _SUPPORTED_ROOT_ENDPOINTS:
        if instruction.method in {"PUT", "PATCH", "DELETE"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PUT/PATCH/DELETE require endpoint /tasks/{task_id}.",
            )
        return

    if _TASK_ENDPOINT_WITH_ID.fullmatch(endpoint):
        if instruction.method in {"GET", "POST"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="/tasks/{task_id} only supports PUT, PATCH, DELETE.",
            )
        return

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported endpoint from routing response.",
    )


def _extract_task_id(endpoint: str) -> int | None:
    match = _TASK_ENDPOINT_WITH_ID.fullmatch(endpoint)
    if not match:
        return None
    return int(match.group(1))


def _coerce_task_id(raw: Any, fallback: int | None) -> int:
    value = raw if raw is not None else fallback
    if value is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Missing task_id for endpoint requiring resource ID.",
        )
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="task_id must be an integer.",
        ) from exc
