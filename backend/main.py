import asyncio
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import backend.config as config
import backend.session as session_store
from backend.agent import run_agent


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(_cleanup_loop())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., max_length=4000)


@app.post("/chat")
async def chat(req: ChatRequest):
    session, is_new = session_store.get_or_create(req.session_id)

    if not session_store.lock(session.session_id):
        raise HTTPException(
            status_code=409,
            detail="Session is busy. Please wait for the current request to finish.",
        )

    async def event_stream():
        try:
            if is_new:
                yield f"data: {json.dumps({'type': 'session', 'session_id': session.session_id})}\n\n"

            session.messages.append({"role": "user", "content": req.message})
            session_store.touch(session.session_id)

            async for event in run_agent(session.messages):
                yield f"data: {json.dumps(event)}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        finally:
            session_store.unlock(session.session_id)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _cleanup_loop():
    """Remove expired sessions every 60 seconds."""
    while True:
        await asyncio.sleep(60)
        for sid in session_store.expired_ids(config.SESSION_TTL_SECONDS):
            session_store.remove(sid)
