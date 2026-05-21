# main.py
from contextlib import asynccontextmanager
from typing import Optional
import os
import shutil
import uuid

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Form
)

from fastapi.responses import FileResponse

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

from services.multimodal_rag import (
    ingest_pdf_to_pgvector
)

# =========================================================
# GLOBALS
# =========================================================

agent_app = None

UPLOAD_DIR = "temp_uploads"
EXPORT_DIR = "exports"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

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

    download_url: Optional[str] = None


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
# =========================================================
# MAIN CHAT ENDPOINT
# =========================================================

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
            "state": state.values,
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
            "state": state.values,
            "next": state.next,
            "requires_input": is_interrupted,
            "interrupt_message": interrupt_obj
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# INGEST ENDPOINT
# =========================================================

@app.post("/ingest")
async def ingest_document(
        payload: ChatInput,
        file: UploadFile = File(...),
        thread_id: str = Form(...)
):

    global agent_app

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    file_path = None

    try:

        file_extension = os.path.splitext(
            file.filename
        )[1]

        local_filename = (
            f"{uuid.uuid4()}{file_extension}"
        )

        file_path = os.path.join(
            UPLOAD_DIR,
            local_filename
        )

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = await ingest_pdf_to_pgvector(
            file_path,
            thread_id
        )

        parsed_text = "\n\n".join([
            page.markdown
            for page in result.markdown.pages
            if page.markdown
        ])

        max_chars = 100000

        if len(parsed_text) > max_chars:
            parsed_text = parsed_text[:max_chars]

        input_state = build_input_message(
            message=payload.message,
            document_text=parsed_text
        )

        result = await agent_app.ainvoke(
            input_state,
            config=config
        )

        if "__interrupt__" in result:

            interrupt_data = (
                result["__interrupt__"][0].value
            )

            return ChatOutput(
                thread_id=thread_id,
                interrupted=True,
                interrupt_data=interrupt_data
            )

        final_message = result["messages"][-1]

        answer = extract_text(
            final_message.content
        )

        return ChatOutput(
            answer=answer,
            thread_id=thread_id
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Agent Error: {str(e)}"
        )

    finally:

        if file_path and os.path.exists(file_path):
            os.remove(file_path)


# =========================================================
# FILE DOWNLOAD
# =========================================================

@app.get("/download/{filename}")
def download_file(filename: str):

    file_path = os.path.join(
        EXPORT_DIR,
        filename
    )

    if not os.path.exists(file_path):

        return {
            "error": "File not found"
        }

    return FileResponse(
        path=file_path,
        filename=filename,
        media_type=(
            "application/"
            "vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
    )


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