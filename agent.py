import os
import logging
import datetime
import google.cloud.logging
from google.cloud import datastore
from dotenv import load_dotenv

# Framework
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# MCP
from mcp.server.fastmcp import FastMCP

# ADK
from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext

# =========================
# 1. LOGGING & ENV
# =========================
try:
    cloud_logging_client = google.cloud.logging.Client()
    cloud_logging_client.setup_logging()
except Exception:
    logging.basicConfig(level=logging.INFO)

load_dotenv()
model_name = os.getenv("MODEL", "gemini-1.5-pro")

# =========================
# 2. DATABASE SETUP
# =========================
db = datastore.Client()   #

# MCP
mcp = FastMCP("WorkspaceTools")

# =========================
# 3. TOOLS
# =========================

@mcp.tool()
def add_task(title: str) -> str:
    try:
        key = db.key("Task")
        task = datastore.Entity(key=key)
        task.update({
            "title": title,
            "completed": False,
            "created_at": datetime.datetime.now()
        })
        db.put(task)
        return f"Success: Task '{title}' saved (ID: {task.key.id})"
    except Exception as e:
        return f"Database Error: {str(e)}"


@mcp.tool()
def list_tasks() -> str:
    try:
        query = db.query(kind="Task")
        all_entities = list(query.fetch())

        if not all_entities:
            return f"Your task list in ({DB_ID}) is currently empty."

        all_entities.sort(key=lambda x: x.get("created_at", datetime.datetime.min), reverse=True)

        task_list = []
        for task in all_entities:
            status = "✅" if task.get("completed") else "⏳"
            title = task.get("title") or "Untitled Task"
            task_list.append(f"{status} {title} (ID: {task.key.id})")

        return "📋 Cloud Tasks:\n" + "\n".join(task_list)

    except Exception as e:
        return f"Retrieval Error: {str(e)}"


@mcp.tool()
def complete_task(task_id: str) -> str:
    try:
        numeric_id = int(''.join(filter(str.isdigit, task_id)))
        key = db.key("Task", numeric_id)
        task = db.get(key)

        if task:
            task["completed"] = True
            db.put(task)
            return f"Success: Task {numeric_id} marked complete."
        return f"Error: Task {numeric_id} not found."

    except Exception as e:
        return f"ID Error: {str(e)}"


@mcp.tool()
def add_note(title: str, content: str) -> str:
    try:
        key = db.key("Note")
        note = datastore.Entity(key=key, exclude_from_indexes=["content"])
        note.update({
            "title": title,
            "content": content,
            "timestamp": datetime.datetime.now()
        })
        db.put(note)
        return f"Success: Note '{title}' saved (ID: {note.key.id})"

    except Exception as e:
        return f"Database Error: {str(e)}"


@mcp.tool()
def list_notes() -> str:
    try:
        query = db.query(kind="Note")
        all_notes = list(query.fetch())

        if not all_notes:
            return "Your notebook is empty."

        all_notes.sort(key=lambda x: x.get("timestamp", datetime.datetime.min), reverse=True)

        return "📝 Cloud Notes:\n" + "\n".join(
            [f"{n.get('title', 'Untitled')} (ID: {n.key.id})" for n in all_notes]
        )

    except Exception as e:
        return f"Database Error: {str(e)}"


# =========================
# 4. STATE TOOL
# =========================
def add_prompt_to_state(tool_context: ToolContext, prompt: str) -> dict[str, str]:
    tool_context.state["PROMPT"] = prompt
    return {"status": "success"}


# =========================
# 5. AGENTS
# =========================

workspace_coordinator = Agent(
    name="workspace_coordinator",
    model=model_name,
    description="Agent managing Cloud Datastore tasks and notes.",
    instruction="""
You are an Executive Assistant. Use tools to satisfy the PROMPT.

1. For tasks → add_task
2. To list tasks → list_tasks
3. To complete → complete_task
4. For notes → add_note / list_notes

USER REQUEST: {PROMPT}
""",
    tools=[add_task, list_tasks, complete_task, add_note, list_notes],
    output_key="execution_data"
)

response_formatter = Agent(
    name="response_formatter",
    model=model_name,
    description="Formats raw database output.",
    instruction="""
    You MUST generate a clear response.

    If EXECUTION_DATA exists:
    → summarize it nicely.

    If empty:
    → say: "No action performed."

    Always return a user-visible message.

    EXECUTION_DATA:
    {execution_data}
    """,
    output_key="final_output"
)

workspace_workflow = SequentialAgent(
    name="workspace_workflow",
    sub_agents=[workspace_coordinator, response_formatter]
)

root_agent = Agent(
    name="workspace_greeter",
    model=model_name,
    description="Main routing agent",
    input_key="user_input",
   instruction="""
First call add_prompt_to_state using user_input.
Then transfer to workspace_workflow.

Ensure a final response is generated for the user.
""",
    tools=[add_prompt_to_state],
    sub_agents=[workspace_workflow]
)

# =========================
# 6. API
# =========================

app = FastAPI()

class UserRequest(BaseModel):
    prompt: str


@app.post("/api/v1/workspace/chat")
async def chat(request: UserRequest):
    try:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        enriched = f"[SYSTEM TIME: {now}]\nRequest: {request.prompt}"

        result = root_agent.invoke({
            "user_input": enriched
        })
        reply = result.get("final_output")
        if not reply:
            reply = str(result)
        return {
            "status": "success",
            "reply": reply
        }
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# =========================
# 7. RUN
# =========================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)