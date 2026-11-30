import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import arxiv
import requests


class PaperTools:
    """Tools for finding research papers on arXiv."""

    def __init__(self, download_dir: str | Path | None = None) -> None:
        self._client = arxiv.Client()
        default_dir = Path(__file__).resolve().parents[2] / "papers"
        self.download_dir = (
            Path(download_dir).resolve() if download_dir is not None else default_dir
        )

    def search_papers(self, query: str, max_results: int = 3) -> list[dict[str, str]]:
        """Find matching arXiv papers, download their PDFs, and return their metadata."""
        search = arxiv.Search(query=query, max_results=max_results)
        papers = []
        for paper in self._client.results(search):
            record = {
                "title": paper.title,
                "url": paper.entry_id,
                "abstract": paper.summary,
            }
            try:
                if not paper.pdf_url:
                    raise ValueError("arXiv did not provide a PDF link.")
                record["pdf_path"] = str(self._download_pdf(paper))
            except (OSError, ValueError) as exc:
                record["pdf_error"] = str(exc)
            papers.append(record)
        return papers

    def _download_pdf(self, paper: arxiv.Result) -> Path:
        filename = re.sub(r"[^a-zA-Z0-9.-]", "_", paper.get_short_id()) + ".pdf"
        destination = self.download_dir / filename
        self.download_dir.mkdir(parents=True, exist_ok=True)
        if destination.is_file():
            with destination.open("rb") as cached:
                if cached.read(5) == b"%PDF-":
                    return destination

        with NamedTemporaryFile(dir=self.download_dir, suffix=".part", delete=False) as file:
            temporary_path = Path(file.name)
            try:
                pdf_url = paper.pdf_url
                if pdf_url.startswith("http://"):
                    pdf_url = "https://" + pdf_url.removeprefix("http://")
                with requests.get(pdf_url, stream=True, timeout=30) as response:
                    response.raise_for_status()
                    for block in response.iter_content(chunk_size=65536):
                        file.write(block)
                file.seek(0)
                if file.read(5) != b"%PDF-":
                    raise ValueError("arXiv did not return a PDF file.")
                file.close()
                temporary_path.replace(destination)
            finally:
                file.close()
                temporary_path.unlink(missing_ok=True)
        return destination
