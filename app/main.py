from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from .agent import run_agent
from .memory import push_message, get_history

app = FastAPI(title="Micro Agent Box")

class AskIn(BaseModel):
    session_id: str
    query: str

class AskOut(BaseModel):
    answer: str
    history: list

@app.post("/ask", response_model=AskOut)
def ask(payload: AskIn):
    push_message(payload.session_id, "user", payload.query)
    answer = run_agent(payload.query)
    push_message(payload.session_id, "assistant", answer)
    return AskOut(answer=answer, history=get_history(payload.session_id))
