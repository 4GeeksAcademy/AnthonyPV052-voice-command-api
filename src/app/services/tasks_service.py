from __future__ import annotations

from fastapi import HTTPException, status

from src.app.schemas.voice import Task, TaskCreate, TaskReplace, TaskUpdate

_tasks: list[dict[str, object]] = []
_next_task_id = 1


def list_tasks() -> list[Task]:
    return [Task.model_validate(task) for task in _tasks]


def create_task(payload: TaskCreate) -> Task:
    global _next_task_id

    new_task = {
        "id": _next_task_id,
        "title": payload.title,
        "done": payload.done,
    }
    _tasks.append(new_task)
    _next_task_id += 1
    return Task.model_validate(new_task)


def replace_task(task_id: int, payload: TaskReplace) -> Task:
    task = _find_task(task_id)
    task["title"] = payload.title
    task["done"] = payload.done
    return Task.model_validate(task)


def update_task(task_id: int, payload: TaskUpdate) -> Task:
    task = _find_task(task_id)
    update_data = payload.model_dump(exclude_unset=True)
    task.update(update_data)
    return Task.model_validate(task)


def delete_task(task_id: int) -> None:
    task = _find_task(task_id)
    _tasks.remove(task)


def _find_task(task_id: int) -> dict[str, object]:
    for task in _tasks:
        if task["id"] == task_id:
            return task

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Task with id {task_id} was not found.",
    )
