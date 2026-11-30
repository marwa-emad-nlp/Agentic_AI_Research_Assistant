# Agentic AI Research Assistant 🔎

ResearchScout is a Python proof of concept for finding papers on arXiv, downloading their PDFs, and summarizing each paper from its extracted text. This is my first agentic AI project. I chose literature discovery to practice tool calling, task delegation, and grounding answers in retrieved evidence.

## 1. Use Case

A researcher can ask, “Find two arXiv papers about large language models and summarize each PDF.” The response includes each paper's title, arXiv link, local PDF path, and individual summary.

## 2. LLM & Framework

| Component | Role |
| --- | --- |
| Python 3.12 | Runs the project and its notebooks. |
| Ollama with Llama 3.2 (`llama3.2:latest`) | Runs the local model used by the supervisor and both agents. |
| LangChain | Builds the specialized agents with `create_agent`. |
| LangGraph Supervisor | Connects the agents with `create_supervisor` and manages handoffs. |
| arXiv API | Supplies paper titles, links, and abstracts through the `arxiv` Python package. |
| pypdf | Extracts text from downloaded PDFs. |

## 3. Agent Workflow

1. **Supervisor** receives the request and delegates paper discovery to the search agent.
2. **Search agent** builds an arXiv query and calls `PaperTools.search_papers(query, max_results)`, which returns metadata and saves each available PDF in the project's `papers/` folder. Set `PaperTools(download_dir=...)` to use another folder.
3. **Supervisor** passes the search results to the summary agent through the shared message history.
4. **Summary agent** reads each distinct local PDF once per batch. For long papers it combines evidence from all excerpts into a single final summary. It saves that summary next to the PDF with the same name and a `.md` extension and returns the saved path. Running the summary again replaces the saved file after the new summary is ready. The agent reports failed downloads, unreadable PDFs, and save errors alongside the other results. Scanned pages require an extractable text layer.

The supervisor compiles the workflow with `.compile()`. The shared message history keeps tool results available to both agents through `output_mode="full_history"`. The `include_agent_name="inline"` setting identifies the agent that wrote a message.

## 4. Project Structure

| Python component | Jupyter test |
| --- | --- |
| [PaperTools](src/paper_tools.py) | [01 · Search arXiv directly](notebooks/01_search_papers.ipynb) |
| [PaperSearchAgent](src/paper_search_agent.py) | [02 · Run the search agent](notebooks/02_paper_search_agent.ipynb) |
| [PaperSummaryAgent](src/paper_summary_agent.py) | [03 · Summarize local PDFs](notebooks/03_paper_summary_agent.ipynb) |
| [PaperResearchSupervisor](src/paper_research_supervisor.py) | [04 · Run both agents through the supervisor](notebooks/04_paper_research_supervisor.ipynb) |

Each notebook imports the classes from `src`, creates objects, and exercises one part of the workflow.

## 5. Run the Notebooks

From the repository folder in PowerShell, create a virtual environment and install the dependencies. Start the Ollama app before pulling the model.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install arxiv requests "langchain>=1,<2" langchain-ollama langgraph-supervisor notebook pypdf
ollama pull llama3.2:latest
.\.venv\Scripts\python.exe -m notebook
```

Open notebook 04 with the project's `.venv` kernel to run search, download, and summarization together. To summarize local files directly, run notebook 03 after downloading PDFs with notebook 01 or 02, or point its `pdf_dir` at your own folder.

## 6. Swarm Architecture

[PaperResearchSwarm](../Swarm_Agents/paper_research_swarm.py) uses the same search and summary agents. The search agent finds papers on arXiv, downloads their PDFs, and hands control directly to the summary agent when the user requests summaries. The summary agent saves one Markdown summary alongside each PDF with the same base name.

From the repository root, install the additional dependency in the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install langgraph-swarm
```

Open the [Swarm notebook](../Swarm_Agents/01_paper_research_swarm.ipynb) with the project's `.venv` kernel and run the cells in order with Ollama running. The notebook checks that `search_papers` is followed by `transfer_to_paper_summary_agent`. A follow-up with the same `thread_id` resumes with the summary agent and reuses the earlier search results. The conversation is stored in memory for the lifetime of the swarm instance. Demo files are saved in `papers/swarm_demo/`.

## 7. Proof-of-Concept Evaluation

A controlled run verified both supervisor handoffs, separate summaries for two PDFs, and reporting of a failed download. Llama 3.2 can still skip a handoff in live runs. Notebook 01 downloads directly, and notebook 03 summarizes local PDFs independently.

For future evaluation, I plan to track whether the supervisor picks the correct agent, whether the top results match the research question, and whether each summary is supported by the paper. CSV and JSON export are planned extensions.
