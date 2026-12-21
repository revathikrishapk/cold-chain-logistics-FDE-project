
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_ollama import ChatOllama

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver


# ============================================================
# 1. SETUP & PATH RESOLUTION
# ============================================================

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

load_dotenv(project_root / ".env")

from src.agent_tools import (
    query_telemetry_db,
    fetch_corridor_conditions,
    search_compliance_sop,
)


# ============================================================
# 2. AGENT STATE
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ============================================================
# 3. LLM INITIALIZATION
# ============================================================

AGENT_LLM_SETTING = os.getenv("Agent_llm", "OLLAMA").strip().upper()

if AGENT_LLM_SETTING == "OPENAI":

    print("Brain Mode: Cloud OpenAI Reasoner (gpt-4o)...")

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
    )

elif AGENT_LLM_SETTING == "DEEPSEEK":

    print("Brain Mode: DeepSeek Cloud Reasoner...")

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model="deepseek-v4-flash",
        temperature=0,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        max_tokens=2048,
    )

else:

    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

    print(f"Brain Mode: Local Ollama Activated ({OLLAMA_MODEL})...")

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0,
        num_predict=1024,
    )


# ============================================================
# 4. TOOL BINDING
# ============================================================

fde_tools = [
    query_telemetry_db,
    fetch_corridor_conditions,
    search_compliance_sop,
]

llm_with_tools = llm.bind_tools(fde_tools)


# ============================================================
# 5. LANGGRAPH REASONING NODE
# ============================================================

def reasoning_node(state: AgentState):

    response = llm_with_tools.invoke(state["messages"])

    return {
        "messages": [response]
    }


# ============================================================
# 6. GRAPH ARCHITECTURE ASSEMBLY
# ============================================================

print("Compiling LangGraph FDE Orchestrator...")

graph_builder = StateGraph(AgentState)

graph_builder.add_node(
    "reasoner",
    reasoning_node,
)

graph_builder.add_node(
    "tools",
    ToolNode(fde_tools),
)

graph_builder.add_edge(
    START,
    "reasoner",
)

graph_builder.add_conditional_edges(
    "reasoner",
    tools_condition,
)

graph_builder.add_edge(
    "tools",
    "reasoner",
)

fde_agent = graph_builder.compile(
    checkpointer=MemorySaver()
)


# ============================================================
# 7. CHAT LOOP TESTING PANEL
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("FDE SUPPLY CHAIN ORCHESTRATOR")
    print("=" * 60)

    print(f"LLM: {AGENT_LLM_SETTING}")
    print(f"OLLAMA MODEL: {os.getenv('OLLAMA_MODEL', 'qwen3:8b')}")
    print(f"EMBEDDINGS: {os.getenv('Embeddings_model', 'LOCAL')}")

    print("=" * 60)

    # --------------------------------------------------------
    # Load system prompt
    # --------------------------------------------------------

    prompt_path = (
        project_root
        / "src"
        / "prompts"
        / "system_prompt.txt"
    )

    try:

        with open(prompt_path, "r", encoding="utf-8") as f:
            system_instructions = f.read()

    except FileNotFoundError:

        print(f"WARNING: System prompt not found: {prompt_path}")

        system_instructions = (
            "You are an AI-powered supply chain operations assistant. "
            "Use available tools to analyze fleet telemetry, weather, "
            "and compliance SOPs before making operational recommendations."
        )

    system_prompt = SystemMessage(
        content=system_instructions
    )

    # --------------------------------------------------------
    # Initialize conversation memory
    # --------------------------------------------------------

    thread_config = {
        "configurable": {
            "thread_id": "production_test_1"
        }
    }

    # --------------------------------------------------------
    # Interactive dispatcher interface
    # --------------------------------------------------------

    print("\nFDE Agent Online.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:

        user_input = input("\nDispatcher > ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("\nFDE Agent shutting down.")
            break

        if not user_input:
            continue

        # Add the system prompt only for the first conversation turn.
        # Subsequent turns retain it through checkpointed memory.

        try:

            events = fde_agent.stream(
                {
                    "messages": (
                        [system_prompt, ("user", user_input)]
                        if not getattr(fde_agent, "_initialized", False)
                        else [("user", user_input)]
                    )
                },
                config=thread_config,
                stream_mode="updates",
            )

            for event in events:

                for node_name, node_state in event.items():

                    if node_name == "tools":

                        print(
                            "\n[System] Executing external tools..."
                        )

                    elif node_name == "reasoner":

                        latest_msg = node_state["messages"][-1]

                        if latest_msg.content:

                            print("\nFDE Agent:")
                            print(latest_msg.content)

            fde_agent._initialized = True

        except Exception as e:

            print(f"\nAgent Error: {e}")
            print("Check Ollama, tool connections, and configuration.")
