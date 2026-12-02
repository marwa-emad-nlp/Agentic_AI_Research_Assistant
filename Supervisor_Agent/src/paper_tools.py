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

    def search_papers(self, query: str, max_results: int = 1) -> list[dict[str, str]]:
        """Find matching arXiv papers, download their PDFs, and return their metadata."""
        if max_results < 1:
            return []
        search = arxiv.Search(query=query, max_results=max_results)
        try:
            results = [
                ({"title": paper.title, "url": paper.entry_id, "abstract": paper.summary},
                 paper.get_short_id(), paper.pdf_url)
                for paper in self._client.results(search)
            ]
        except arxiv.HTTPError as exc:
            if exc.status != 403:
                raise
            try:
                results = self._search_openalex(query, max_results)
            except requests.RequestException as fallback_error:
                raise exc from fallback_error

        papers = []
        for record, paper_id, pdf_url in results:
            try:
                if not pdf_url:
                    raise ValueError("arXiv did not provide a PDF link.")
                record["pdf_path"] = str(self._download_pdf(paper_id, pdf_url))
            except (OSError, ValueError) as exc:
                record["pdf_error"] = str(exc)
            papers.append(record)
        return papers

    @staticmethod
    def _search_openalex(query: str, max_results: int) -> list[tuple[dict[str, str], str, str]]:
        response = requests.get(
            "https://api.openalex.org/works",
            params={
                "search": query,
                "filter": "locations.source.id:S4306400194",
                "per-page": min(max_results, 100),
                "select": "title,locations",
            },
            timeout=15,
        )
        response.raise_for_status()
        results = []
        seen_ids = set()
        for work in response.json()["results"]:
            for location in work["locations"]:
                match = re.fullmatch(
                    r"https?://arxiv\.org/abs/([\w./-]+)", location.get("landing_page_url") or ""
                )
                if match and match[1] not in seen_ids:
                    paper_id = match[1]
                    seen_ids.add(paper_id)
                    record = {
                        "title": work["title"],
                        "url": f"https://arxiv.org/abs/{paper_id}",
                        "abstract": "",
                        "metadata_source": "OpenAlex",
                    }
                    results.append((record, paper_id, f"https://arxiv.org/pdf/{paper_id}"))
                    break
        return results

    def _download_pdf(self, paper_id: str, pdf_url: str) -> Path:
        filename = re.sub(r"[^a-zA-Z0-9.-]", "_", paper_id) + ".pdf"
        destination = self.download_dir / filename
        self.download_dir.mkdir(parents=True, exist_ok=True)
        if destination.is_file():
            with destination.open("rb") as cached:
                if cached.read(5) == b"%PDF-":
                    return destination

        with NamedTemporaryFile(dir=self.download_dir, suffix=".part", delete=False) as file:
            temporary_path = Path(file.name)
            try:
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
