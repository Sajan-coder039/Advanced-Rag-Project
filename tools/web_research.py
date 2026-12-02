from concurrent.futures import ThreadPoolExecutor, as_completed
import ipaddress
import os
import socket
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import httpx
from langchain_core.documents import Document
from langchain_core.tools import tool

from ingestion.cleaner import TextCleaner


DEFAULT_USER_AGENT = "AdvancedRAGStudio/0.1 (Research Tool)"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _validate_public_http_url(url: str) -> str:
    """Validate that a URL is HTTP/HTTPS and does not point to loopback/private network addresses."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid HTTP(S) URL: {url}")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"URL missing hostname: {url}")

    lowered = hostname.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"} or lowered.endswith(".local"):
        raise ValueError(f"Refusing local/internal hostname: {hostname}")

    try:
        addr_info = socket.getaddrinfo(hostname, None)
        for item in addr_info:
            ip_str = item[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                raise ValueError(f"Refusing non-public IP address for {hostname}")
    except socket.gaierror:
        # Allow unit tests with mocked HTTP transports or handle network failure at request time.
        pass

    return cleaned


class TavilyWebSearchTool:
    """Live web search client backed by the Tavily Search API."""

    API_URL = "https://api.tavily.com/search"

    def __init__(self, api_key: Optional[str] = None, timeout: float = 15.0):
        self.api_key = (api_key or os.getenv("TAVILY_API_KEY") or "").strip()
        self.timeout = timeout
        self.cleaner = TextCleaner()

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        topic: str = "general",
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        client: Optional[httpx.Client] = None,
    ) -> List[Document]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY is not configured.")

        payload: Dict[str, Any] = {
            "api_key": self.api_key,
            "query": query.strip(),
            "max_results": max(1, min(int(max_results), 15)),
            "search_depth": search_depth if search_depth in {"basic", "advanced"} else "basic",
            "topic": topic if topic in {"general", "news"} else "general",
            "include_raw_content": False,
        }
        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains

        if client is not None:
            response = client.post(self.API_URL, json=payload, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as session:
                response = session.post(self.API_URL, json=payload)

        response.raise_for_status()
        data = response.json()

        documents: List[Document] = []
        for idx, item in enumerate(data.get("results", []), start=1):
            raw_content = item.get("content") or ""
            cleaned = self.cleaner.clean_text(raw_content) if raw_content.strip() else ""
            if not cleaned:
                continue

            url = item.get("url", "")
            title = item.get("title") or url or f"Web Result {idx}"
            documents.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": url,
                        "url": url,
                        "title": title,
                        "file_name": title,
                        "file_type": "web",
                        "page": "Web",
                        "retrieval_method": "web_tavily",
                        "retrieval_score": float(item.get("score", 0.0)),
                        "published_date": item.get("published_date"),
                    },
                )
            )
        return documents


class WebPageScraperTool:
    """Fetch and extract readable text from public web pages."""

    def __init__(self, timeout: float = 15.0, max_chars: int = 40000):
        self.timeout = timeout
        self.max_chars = max_chars
        self.cleaner = TextCleaner()

    def fetch(
        self,
        url: str,
        client: Optional[httpx.Client] = None,
    ) -> Document:
        valid_url = _validate_public_http_url(url)
        headers = {"User-Agent": DEFAULT_USER_AGENT}

        if client is not None:
            response = client.get(valid_url, headers=headers, timeout=self.timeout, follow_redirects=True)
        else:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as session:
                response = session.get(valid_url, headers=headers)

        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()

        if "html" in content_type or "<html" in response.text[:500].lower():
            soup = BeautifulSoup(response.text, "html.parser")
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else valid_url
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
                tag.decompose()
            raw_text = soup.get_text(separator="\n", strip=True)
        else:
            title = valid_url
            raw_text = response.text

        cleaned = self.cleaner.clean_text(raw_text)
        if not cleaned:
            raise ValueError(f"No readable text extracted from {valid_url}")

        if len(cleaned) > self.max_chars:
            cleaned = cleaned[: self.max_chars]

        final_url = str(response.url) if hasattr(response, "url") else valid_url
        return Document(
            page_content=cleaned,
            metadata={
                "source": final_url,
                "url": final_url,
                "title": title,
                "file_name": title,
                "file_type": "web_page",
                "page": "Web",
                "retrieval_method": "web_fetch",
                "retrieval_score": None,
            },
        )


class ArxivResearchTool:
    """Search academic papers via the public arXiv Atom API."""

    API_URL = "https://export.arxiv.org/api/query"

    def __init__(self, timeout: float = 12.0):
        self.timeout = timeout
        self.cleaner = TextCleaner()

    def search(
        self,
        query: str,
        max_results: int = 4,
        client: Optional[httpx.Client] = None,
    ) -> List[Document]:
        if not query.strip():
            raise ValueError("arXiv query cannot be empty.")

        clean_query = " ".join(query.strip().split())
        params = {
            "search_query": f"all:{clean_query}",
            "start": 0,
            "max_results": max(1, min(int(max_results), 10)),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        headers = {"User-Agent": DEFAULT_USER_AGENT}

        if client is not None:
            response = client.get(self.API_URL, params=params, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout, follow_redirects=True) as session:
                response = session.get(self.API_URL, params=params, headers=headers)

        response.raise_for_status()
        root = ET.fromstring(response.text)

        documents: List[Document] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            title_el = entry.find("atom:title", ATOM_NS)
            summary_el = entry.find("atom:summary", ATOM_NS)
            id_el = entry.find("atom:id", ATOM_NS)
            published_el = entry.find("atom:published", ATOM_NS)

            title = self.cleaner.clean_text(title_el.text or "") if title_el is not None else "Untitled arXiv Paper"
            summary = self.cleaner.clean_text(summary_el.text or "") if summary_el is not None else ""
            entry_url = (id_el.text or "").strip() if id_el is not None else ""
            published = (published_el.text or "")[:10] if published_el is not None else "Unknown"
            authors = [
                (a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
                for a in entry.findall("atom:author", ATOM_NS)
            ]
            authors = [a for a in authors if a]
            authors_str = ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else "")

            pdf_url = ""
            for link in entry.findall("atom:link", ATOM_NS):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href", "")
                    break

            body = (
                f"Title: {title}\n"
                f"Authors: {authors_str or 'Unknown'}\n"
                f"Published: {published}\n"
                f"Abstract:\n{summary}"
            )

            documents.append(
                Document(
                    page_content=body,
                    metadata={
                        "source": entry_url,
                        "url": entry_url,
                        "pdf_url": pdf_url,
                        "title": title,
                        "file_name": f"[arXiv] {title}",
                        "file_type": "arxiv",
                        "page": published,
                        "authors": authors_str,
                        "published_date": published,
                        "retrieval_method": "web_arxiv",
                        "retrieval_score": None,
                    },
                )
            )
        return documents


class WikipediaResearchTool:
    """Search and fetch encyclopedic extracts via the Wikipedia MediaWiki API."""

    API_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self.cleaner = TextCleaner()

    def search(
        self,
        query: str,
        max_results: int = 3,
        client: Optional[httpx.Client] = None,
    ) -> List[Document]:
        if not query.strip():
            raise ValueError("Wikipedia query cannot be empty.")

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query.strip(),
            "gsrlimit": max(1, min(int(max_results), 8)),
            "prop": "extracts|info",
            "exintro": True,
            "explaintext": True,
            "inprop": "url",
            "format": "json",
        }
        headers = {"User-Agent": DEFAULT_USER_AGENT}

        if client is not None:
            response = client.get(self.API_URL, params=params, headers=headers, timeout=self.timeout)
        else:
            with httpx.Client(timeout=self.timeout) as session:
                response = session.get(self.API_URL, params=params, headers=headers)

        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})

        ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
        documents: List[Document] = []
        for page in ordered:
            extract = self.cleaner.clean_text(page.get("extract", ""))
            if not extract:
                continue
            title = page.get("title", "Wikipedia Article")
            url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            documents.append(
                Document(
                    page_content=f"{title}\n\n{extract}",
                    metadata={
                        "source": url,
                        "url": url,
                        "title": title,
                        "file_name": f"[Wiki] {title}",
                        "file_type": "wikipedia",
                        "page": "Wikipedia",
                        "retrieval_method": "web_wikipedia",
                        "retrieval_score": None,
                    },
                )
            )
        return documents


class WebResearchToolkit:
    """Coordinated multi-source web research toolkit (Tavily, arXiv, Wikipedia, URL fetch)."""

    VALID_SOURCES = ("tavily", "arxiv", "wikipedia")

    def __init__(self, tavily_api_key: Optional[str] = None):
        self.tavily = TavilyWebSearchTool(api_key=tavily_api_key)
        self.scraper = WebPageScraperTool()
        self.arxiv = ArxivResearchTool()
        self.wikipedia = WikipediaResearchTool()

    def available_sources(self) -> List[str]:
        sources = []
        if self.tavily.is_configured():
            sources.append("tavily")
        sources.extend(["arxiv", "wikipedia"])
        return sources

    def search(
        self,
        query: str,
        sources: Optional[List[str]] = None,
        max_results_per_source: int = 4,
        search_depth: str = "basic",
    ) -> Dict[str, Any]:
        """Run selected web research tools in parallel and return combined documents + errors."""
        if not query.strip():
            raise ValueError("Research query cannot be empty.")

        requested = sources or self.available_sources()
        active = [s.lower() for s in requested if s.lower() in self.VALID_SOURCES]
        if not active:
            raise ValueError(f"No valid web sources selected. Choose from {self.VALID_SOURCES}.")

        tasks = {}
        results_by_source: Dict[str, List[Document]] = {}
        errors: Dict[str, str] = {}

        with ThreadPoolExecutor(max_workers=len(active)) as executor:
            for src in active:
                if src == "tavily":
                    if not self.tavily.is_configured():
                        errors["tavily"] = "TAVILY_API_KEY is not configured."
                        continue
                    tasks[executor.submit(
                        self.tavily.search,
                        query,
                        max_results=max_results_per_source,
                        search_depth=search_depth,
                    )] = "tavily"
                elif src == "arxiv":
                    tasks[executor.submit(
                        self.arxiv.search,
                        query,
                        max_results=max_results_per_source,
                    )] = "arxiv"
                elif src == "wikipedia":
                    tasks[executor.submit(
                        self.wikipedia.search,
                        query,
                        max_results=min(max_results_per_source, 4),
                    )] = "wikipedia"

            for future in as_completed(tasks):
                src_name = tasks[future]
                try:
                    results_by_source[src_name] = future.result()
                except Exception as exc:
                    errors[src_name] = str(exc)
                    results_by_source[src_name] = []

        combined: List[Document] = []
        seen_urls = set()
        for src in active:
            for doc in results_by_source.get(src, []):
                url = doc.metadata.get("url") or doc.metadata.get("source")
                if url and url in seen_urls:
                    continue
                if url:
                    seen_urls.add(url)
                combined.append(doc)

        return {
            "query": query,
            "documents": combined,
            "by_source": results_by_source,
            "errors": errors,
        }

    def fetch_url(self, url: str) -> Document:
        """Fetch and extract readable content from a single public URL."""
        return self.scraper.fetch(url)

    def as_langchain_tools(self) -> List[Any]:
        """Expose web research capabilities as LangChain @tool callables."""
        toolkit = self

        @tool("web_search")
        def web_search_tool(query: str) -> str:
            """Search the live web for up-to-date facts, documentation, and articles."""
            docs = toolkit.tavily.search(query=query, max_results=4)
            return "\n\n".join(
                f"[{d.metadata.get('title')}] ({d.metadata.get('url')})\n{d.page_content}"
                for d in docs
            )

        @tool("arxiv_search")
        def arxiv_search_tool(query: str) -> str:
            """Search academic machine learning and scientific papers on arXiv."""
            docs = toolkit.arxiv.search(query=query, max_results=3)
            return "\n\n".join(
                f"[{d.metadata.get('title')}] ({d.metadata.get('url')})\n{d.page_content}"
                for d in docs
            )

        @tool("wikipedia_search")
        def wikipedia_search_tool(query: str) -> str:
            """Look up foundational definitions and encyclopedic summaries on Wikipedia."""
            docs = toolkit.wikipedia.search(query=query, max_results=2)
            return "\n\n".join(
                f"[{d.metadata.get('title')}] ({d.metadata.get('url')})\n{d.page_content}"
                for d in docs
            )

        @tool("fetch_webpage")
        def fetch_webpage_tool(url: str) -> str:
            """Fetch and extract readable text content from a public HTTP(S) URL."""
            doc = toolkit.scraper.fetch(url=url)
            return f"[{doc.metadata.get('title')}] ({doc.metadata.get('url')})\n{doc.page_content}"

        return [web_search_tool, arxiv_search_tool, wikipedia_search_tool, fetch_webpage_tool]
