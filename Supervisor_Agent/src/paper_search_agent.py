from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from .paper_tools import PaperTools


class PaperSearchAgent:
    """Find arXiv papers through the paper search tool."""

    def __init__(
        self, model: BaseChatModel, paper_tools: PaperTools, *, handoff: BaseTool | None = None
    ) -> None:
        tools = [paper_tools.search_papers]
        handoff_prompt = ""
        if handoff is not None:
            tools.append(handoff)
            handoff_prompt = (
                f" After search_papers returns papers, call {handoff.name} "
                "as your only next tool call when the user requests summaries. "
                "The summary agent can read the PDF paths in the search results."
            )
        self.graph = create_agent(
            model=model,
            tools=tools,
            name="paper_search_agent",
            middleware=[self._focus_search_context],
            system_prompt=(
                "You are a research paper search specialist. "
                "Your first action on every delegated search request must be "
                "a search_papers tool call. Use an English arXiv query and "
                "respect the requested result count. "
                "Report only papers returned by the tool, with their titles "
                "source URLs and local PDF paths. Report PDF download failures "
                "and say if the search returns no papers."
                + handoff_prompt
            ),
        )

    @staticmethod
    @wrap_model_call
    def _focus_search_context(request, handler):
        """Give the search model the user's request and its own tool exchange."""
        for index in range(len(request.messages) - 1, -1, -1):
            message = request.messages[index]
            if message.type == "tool" and message.name == "transfer_to_paper_search_agent":
                user_message = next(
                    item for item in reversed(request.messages[:index])
                    if item.type == "human"
                )
                return handler(request.override(
                    messages=[user_message, *request.messages[index + 1:]]
                ))
        return handler(request)

    def invoke(self, request: str) -> dict:
        """Run the search agent on its own and return its message history."""
        return self.graph.invoke({"messages": [{"role": "user", "content": request}]})
