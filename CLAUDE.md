# LCA LC Foundations - Project Notes

## Project Overview
LangChain Academy foundations course. Notebooks covering LangChain agents, tools, MCP, memory, state, and runtime context.

## Model Configuration
- Default model provider: **Groq** (free tier)
- Preferred model: `llama-3.3-70b-versatile` — best free-tier Groq model for tool calling
- Smaller model: `meta-llama/llama-4-scout-17b-16e-instruct` — works for simple tasks but struggles with complex tool schemas
- Always use `init_chat_model()` from `langchain.chat_models` to initialize models

```python
from langchain.chat_models import init_chat_model
model = init_chat_model("llama-3.3-70b-versatile", model_provider="groq")
```

## MCP Transport Types
- **`stdio`** — for local MCP servers (runs a subprocess on your machine). Requires `command` and `args`.
- **`streamable_http`** — for remote/hosted MCP servers (communicates over HTTP). Requires `url`.

```python
# Local server
"local_server": {"transport": "stdio", "command": "python", "args": ["server.py"]}

# Remote server
"travel_server": {"transport": "streamable_http", "url": "https://mcp.kiwi.com"}
```

## Runtime Context vs Agent State

### Runtime Context (`context_schema`)
- Passed by the **caller** at invocation time
- **Read-only** — agent/tools cannot modify it
- **Not persisted** across turns
- Use case: user settings, config, permissions, locale
- Schema: plain `dataclass`

```python
from dataclasses import dataclass

@dataclass
class ColourContext:
    favourite_colour: str = "blue"

agent = create_agent(model=model, context_schema=ColourContext)

# Caller provides context
response = agent.invoke({"messages": [...]}, context=ColourContext(favourite_colour="green"))

# Tool reads it (read-only)
@tool
def get_colour(runtime: ToolRuntime) -> str:
    return runtime.context.favourite_colour
```

### Agent State (`state_schema`)
- Managed by the **agent itself** — tools can read AND write
- **Persisted across turns** via checkpointer (e.g., `InMemorySaver`)
- Use case: data discovered during conversation, accumulated info, agent memory
- Schema: extends `AgentState`

```python
from langchain.agents import AgentState

class CustomState(AgentState):
    favourite_colour: str

agent = create_agent(model=model, state_schema=CustomState, checkpointer=InMemorySaver())

# Tool reads state
@tool
def read_colour(runtime: ToolRuntime) -> str:
    return runtime.state["favourite_colour"]

# Tool writes to state
@tool
def update_colour(favourite_colour: str, runtime: ToolRuntime) -> Command:
    return Command(update={"favourite_colour": favourite_colour,
        "messages": [ToolMessage("Updated", tool_call_id=runtime.tool_call_id)]})
```

### Decision Guide
| Need | Use |
|---|---|
| Data from outside the conversation (DB, user profile) | Runtime Context |
| Agent should NOT be able to change it | Runtime Context |
| Data discovered during the conversation | Agent State |
| Needs to persist across turns | Agent State |
| Both static config + dynamic learned data | Both together |

## Multi-Agent (Subagent) Pattern

### Tools vs Subagents
- **Tools** — deterministic Python functions, no LLM involved, cheap, predictable
- **Subagents** — full LLM agents with their own tools and system prompts, can reason and chain multiple steps

Use tools for single well-defined operations. Use subagents when multi-step reasoning or domain expertise is needed.

### Architecture Pattern (Coordinator + Subagents)

```
Coordinator Agent (LLM)
  ├── wrapper_tool_1 → Subagent 1 (LLM + specialized tools)
  ├── wrapper_tool_2 → Subagent 2 (LLM + specialized tools)
  └── update_state   → writes user input params to state
```

**Step-by-step flow:**
1. Define specialized tools (MCP tools, web search, DB queries, etc.)
2. Define `AgentState` to hold **user input parameters** (not tool results)
3. Create **subagents**, each with their own tools and system prompt
4. Define **wrapper tools** that read from state and delegate to subagents
5. Define an `update_state` tool to extract user info into state
6. Create **coordinator agent** with wrapper tools + update_state + state_schema
7. Coordinator: extracts user info → updates state → delegates to subagents → synthesizes answer

### Example (Wedding Planner)

```python
# 1. State holds user INPUT parameters, not tool results
class WeddingState(AgentState):
    origin: str
    destination: str
    guest_count: str
    genre: str

# 2. Create subagents with specialized tools
travel_agent = create_agent(model=model, tools=[flight_tools], system_prompt="...")
venue_agent = create_agent(model=model, tools=[web_search], system_prompt="...")

# 3. Wrapper tools read state and delegate to subagents
@tool
def search_flights(runtime: ToolRuntime) -> str:
    origin = runtime.state["origin"]          # read from state
    destination = runtime.state["destination"]
    response = travel_agent.invoke({"messages": [HumanMessage(content=f"Find flights from {origin} to {destination}")]})
    return response["messages"][-1].content   # result flows back as message, NOT into state

# 4. update_state tool writes user params to state
@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> Command:
    return Command(update={"origin": origin, "destination": destination,
        "guest_count": guest_count, "genre": genre,
        "messages": [ToolMessage("Updated", tool_call_id=runtime.tool_call_id)]})

# 5. Coordinator orchestrates everything
coordinator = create_agent(
    model=model,
    tools=[search_flights, search_venues, suggest_playlist, update_state],
    state_schema=WeddingState,
    system_prompt="..."
)
```

### Key Points
- **ToolRuntime is auto-injected** by LangChain when it sees `runtime: ToolRuntime` in the function signature — you don't pass it manually
- **State holds input params**, tool results flow back as message content
- **Subagents start fresh** each call — no shared memory between them by default
- Context sharing between subagents: main agent orchestrates what each subagent receives via the message it constructs

### Context Sharing Between Subagents

| Method | Shared? | Persistence | Complexity |
|---|---|---|---|
| Message passing (most common) | Main agent relays relevant info | None | Simplest |
| Same checkpointer + thread_id | Shared conversation history | Across turns | Medium |
| Runtime context | Same read-only config | Per invocation | Medium |

## Groq + Tool Calling Gotchas
- Smaller models (Scout 17B) often send malformed tool parameters (e.g., stringified JSON objects instead of actual objects, empty strings for optional fields)
- Use `llama-3.3-70b-versatile` for any tool calling that involves complex schemas
- When a tool has required parameters, include hints in the user message (e.g., specify timezone explicitly) to help the model fill them correctly

## Key Imports
```python
from langchain.agents import create_agent, AgentState
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain.messages import HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
```
