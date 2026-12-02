import json
from uuid import uuid4

import arxiv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelResponse, wrap_model_call, wrap_tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

from .paper_tools import PaperTools


class PaperSearchAgent:
    """Find arXiv papers through the paper search tool."""

    name = "paper_search_agent"

    def __init__(
        self, model: BaseChatModel, paper_tools: PaperTools, *, handoff: BaseTool | None = None
    ) -> None:
        tools = [paper_tools.search_papers]
        middleware = [self._focus_search_context, self._report_arxiv_error]
        handoff_prompt = ""
        if handoff is not None:
            tools.append(handoff)
            middleware.append(self._honor_explicit_handoff)
            handoff_prompt = (
                f" After search_papers returns papers, call {handoff.name} "
                "as your only next tool call when the user requests summaries. "
                "The summary agent can read the PDF paths in the search results."
            )
        self.graph = create_agent(
            model=model,
            tools=tools,
            name=self.name,
            middleware=middleware,
            system_prompt=(
                "You are a research paper search specialist. "
                "Your first action on every delegated search request must be "
                "a search_papers tool call. Use an English arXiv query and "
                "respect the requested result count. "
                "Report only papers returned by the tool, with their titles "
                "source URLs and local PDF paths. Report PDF download failures "
                "and say if the search returns no papers. If the search tool reports "
                "an API error, report it and finish the turn without retrying or handing off."
                + handoff_prompt
            ),
        )

    @staticmethod
    @wrap_model_call
    def _honor_explicit_handoff(request, handler):
        """Run the requested handoff after a search returns a local PDF."""
        last = request.messages[-1]
        if last.type == "tool" and last.name == "search_papers" and last.status == "success":
            user = next(message for message in reversed(request.messages) if message.type == "human")
            explicit_handoff = "hand off to the summary agent" in user.text.lower()
            if explicit_handoff and any(paper.get("pdf_path") for paper in json.loads(last.text)):
                return ModelResponse(result=[AIMessage(content="", tool_calls=[{
                    "name": "transfer_to_paper_summary_agent",
                    "args": {},
                    "id": uuid4().hex,
                }])])
        return handler(request)

    @staticmethod
    @wrap_tool_call
    def _report_arxiv_error(request, handler):
        """Return arXiv HTTP failures as tool errors instead of crashing the agent."""
        try:
            return handler(request)
        except arxiv.HTTPError as exc:
            return ToolMessage(
                content=f"arXiv rejected the search request (HTTP {exc.status}).",
                name=request.tool_call["name"],
                tool_call_id=request.tool_call["id"],
                status="error",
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
