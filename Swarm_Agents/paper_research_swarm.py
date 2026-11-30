from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph_swarm import create_handoff_tool, create_swarm

from Supervisor_Agent.src.paper_search_agent import PaperSearchAgent
from Supervisor_Agent.src.paper_summary_agent import PaperSummaryAgent
from Supervisor_Agent.src.paper_tools import PaperTools


class PaperResearchSwarm:
    """Run a research request with a direct search-to-summary handoff."""

    def __init__(self, model: BaseChatModel, paper_tools: PaperTools) -> None:
        summary_agent = PaperSummaryAgent(model)
        transfer_to_summary = create_handoff_tool(
            agent_name=summary_agent.graph.name,
            description="Transfer to the summary agent after finding papers when summaries are requested.",
        )
        search_agent = PaperSearchAgent(model, paper_tools, handoff=transfer_to_summary)
        self.graph = create_swarm(
            [search_agent.graph, summary_agent.graph],
            default_active_agent=search_agent.graph.name,
        ).compile(checkpointer=InMemorySaver())

    def invoke(self, request: str, *, thread_id: str | None = None) -> dict:
        """Send a message to a new or existing research conversation."""
        if thread_id is None:
            thread_id = uuid4().hex
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(
            {"messages": [{"role": "user", "content": request}]},
            config=config,
        )
        return {**result, "answer": result["messages"][-1].content, "thread_id": thread_id}
