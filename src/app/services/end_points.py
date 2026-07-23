from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()

class Task(BaseModel):
    title: str
    done: bool

class TaskUpdate(BaseModel):
    title: str | None = None
    done: bool | None = None

tasks = [
    {"id": 1, "title": "Comprar pan", "done": False},
    {"id": 2, "title": "Pasear al perro", "done": False},
]
@app.get("/tasks", response_model=list[Task])
async def get_tasks():
    return tasks

@app.post("/tasks", response_model=Task, status_code=201)
async def create_task(task: Task):
    new_task = {"id": len(tasks) + 1, **task.dict()}
    tasks.append(new_task)
    return new_task

@app.put("/tasks/{task_id}")
def replace_task(task_id: int, task: Task):
    for t in tasks:
        if t["id"] == task_id:
            t.update(task.dict())
            return t
    raise HTTPException(status_code=404, detail="Task not found")

@app.patch("/tasks/{task_id}")
async def update_task(task_id: int, task: TaskUpdate):
    for t in tasks:
        if t["id"] == task_id:
            update_data = task.dict(exclude_unset=True)
            t.update(update_data)
            return t
    raise HTTPException(status_code=404, detail="Task not found")
@app.delete("/tasks/{task_id}", status_code=204)
async def delete_task(task_id: int):
    for t in tasks:
        if t["id"] == task_id:
            tasks.remove(t)
            return
    raise HTTPException(status_code=404, detail="Task not found")