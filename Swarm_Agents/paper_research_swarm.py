from langchain_core.language_models import BaseChatModel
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
        ).compile()

    def invoke(self, request: str) -> dict:
        """Start a new research request and return the trace and final answer."""
        result = self.graph.invoke({"messages": [{"role": "user", "content": request}]})
        return {**result, "answer": result["messages"][-1].content}
