from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from typing import TypedDict, Annotated
import operator

from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from utils.logger_handler import logger
from agent.tools.agent_tools import (rag_retrieve, get_weather, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]


class ReactAgent:
    def __init__(self):
        tools = [rag_retrieve, get_weather, get_user_location, get_user_id,
                 get_current_month, fetch_external_data, fill_context_for_report]

        self.tool_node = ToolNode(tools)
        self.model_with_tools = chat_model.bind_tools(tools)
        self.system_prompt = load_system_prompts()
        self.graph = self._build_graph()

    def _call_model(self, state: AgentState):
        messages = state["messages"]
        response = self.model_with_tools.invoke(messages)
        return {"messages": [response]}

    def _should_continue(self, state: AgentState):
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return END

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._call_model)
        workflow.add_node("tools", self.tool_node)
        workflow.set_entry_point("agent")
        workflow.add_conditional_edges("agent", self._should_continue, {"tools": "tools", END: END})
        workflow.add_edge("tools", "agent")
        return workflow.compile()

    def execute_stream(self, query: str):
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=query),
        ]

        logger.info(f"[agent] Executing query: {query[:50]}...")

        for chunk in self.graph.stream(
            {"messages": messages},
            stream_mode="values",
        ):
            if "messages" in chunk:
                latest = chunk["messages"][-1]
                # Skip system and human messages
                if isinstance(latest, (SystemMessage, HumanMessage)):
                    continue
                # Yield only final AI response (no tool calls)
                if isinstance(latest, AIMessage) and latest.content and not latest.tool_calls:
                    yield latest.content + "\n"


if __name__ == '__main__':
    agent = ReactAgent()
    for chunk in agent.execute_stream("扫地机器人有哪些主要功能？"):
        print(chunk, end="", flush=True)
