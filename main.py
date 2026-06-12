# main.py
from contextlib import asynccontextmanager
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
import uuid
from fastapi import (
    FastAPI,
    HTTPException,
    Form
)
from pydantic import BaseModel

# =========================================================
# LANGGRAPH
# =========================================================

from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver
)

from langgraph.types import Command

# =========================================================
# APP IMPORTS
# =========================================================

from agent.utils.config import NEON_DATABASE_URL

from agent.utils.workflow import build_workflow

from agent.utils.subgraphs.graph import (
    build_general_subgraph
)

from agent.startup.mcp import initialize_mcp

# =========================================================
# GLOBALS
# =========================================================

agent_app = None


# =========================================================
# LIFESPAN
# =========================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_app

    deps = await initialize_mcp()

    subgraph = build_general_subgraph(
        deps["tool_node"]
    )

    workflow = build_workflow(subgraph)

    async with AsyncPostgresSaver.from_conn_string(
            NEON_DATABASE_URL
    ) as saver:
        await saver.setup()

        agent_app = workflow.compile(
            checkpointer=saver
        )

        print(
            "🚀 Medical Multi-Agent System Online"
        )

        yield

    print("🔌 Closing Connections...")


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI(
    title="Medical Multi-Agent System",
    lifespan=lifespan
)
app.add_middleware(
    CORSMiddleware,
    allow_origins="http://localhost:4200",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# API MODELS
# =========================================================


class ChatInput(BaseModel):
    message: str
    thread_id: Optional[str] = None


class ResumeInput(BaseModel):
    thread_id: str
    physician_feedback: str


class ChatOutput(BaseModel):
    answer: Optional[str] = None

    thread_id: str

    interrupted: bool = False

    interrupt_data: Optional[dict] = None


# =========================================================
# HELPERS
# =========================================================

def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    return str(content)


def build_input_message(
        message: str,
        document_text: Optional[str] = None
):
    if document_text:
        return {
            "messages": [
                (
                    "user",
                    f"""
User question:
{message}

Document:
{document_text}
"""
                )
            ]
        }

    return {
        "messages": [
            (
                "user",
                f"""
User question:
{message}
"""
            )
        ]
    }


# =========================================================
# MAIN CHAT ENDPOINT
# =========================================================
def get_last_ai_message(state):
    messages = state.values.get("messages", [])

    for msg in reversed(messages):
        if msg.type == "ai" and isinstance(msg.content, str) and msg.content.strip():
            return msg.content

    return None


@app.post("/chat")
async def chat_with_agent(
        message: Optional[str] = Form(None),
        thread_id: Optional[str] = Form(None),
):
    global agent_app

    if not message:
        raise HTTPException(
            status_code=400,
            detail="message is required"
        )

    thread_id = thread_id or str(uuid.uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    initial_state = {
        "messages": [
            ("user", message)
        ]

    }

    try:

        result = await agent_app.ainvoke(
            initial_state,
            config=config
        )

        state = await agent_app.aget_state(config)

        # =================================================
        # INTERRUPT DETECTION (ROBUST)
        # =================================================

        interrupt_obj = None

        if isinstance(result, dict) and result.get("__interrupt__"):
            interrupt_obj = result["__interrupt__"][0].value

        is_interrupted = bool(interrupt_obj or state.next)

        return {
            "thread_id": thread_id,
            "state": state.values["messages"][-1].content,
            "next": state.next,
            "requires_input": is_interrupted,
            "interrupt_message": interrupt_obj
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_state/{thread_id}")
async def get_state(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    try:

        state = await agent_app.aget_state(config)

        is_interrupted = state.next and len(state.next) > 0

        return {
            "state": state.values,
            "next": state.next,
            "requires_input": is_interrupted,
            "current_step": state.values.get("current_step", "unknown")
        }

    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# =========================================================
# RESUME INTERRUPTED WORKFLOW
# =========================================================
@app.post("/resume")
async def resume_chat(data: ResumeInput):
    config = {
        "configurable": {
            "thread_id": data.thread_id
        }
    }

    try:

        result = await agent_app.ainvoke(
            Command(resume=data.physician_feedback),
            config=config
        )

        state = await agent_app.aget_state(config)

        interrupt_obj = None

        if isinstance(result, dict) and result.get("__interrupt__"):
            interrupt_obj = result["__interrupt__"][0].value

        is_interrupted = bool(interrupt_obj or state.next)

        return {
            "state": state.values["messages"][-1].content,
            "next": state.next,
            "requires_input": is_interrupted,
            "interrupt_message": interrupt_obj
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
