
from pathlib import Path
from typing import List

import pymupdf
from docx import Document as DocxDocument
from bs4 import BeautifulSoup
from langchain_core.documents import Document


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {
        ".pdf", ".docx", ".txt", ".html", ".htm"
    }

    def load(self, file_path: str) -> List[Document]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError(f"Not a file: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported format: {extension}")

        if extension == ".pdf":
            return self._load_pdf(path)

        if extension == ".docx":
            return self._load_docx(path)

        if extension == ".txt":
            return self._load_txt(path)

        if extension in {".html", ".htm"}:
            return self._load_html(path)

        return []

    def _metadata(self, path: Path, file_type: str):
        return {
            "source": str(path.resolve()),
            "file_name": path.name,
            "file_type": file_type,
        }

    def _load_pdf(self, path: Path) -> List[Document]:
        documents = []

        try:
            with pymupdf.open(path) as pdf:

                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text")

                    if text.strip():
                        metadata = self._metadata(path, "pdf")
                        metadata["page"] = page_number

                        documents.append(
                            Document(
                                page_content=text,
                                metadata=metadata
                            )
                        )

        except Exception as error:
            raise RuntimeError(
                f"Failed to load PDF {path}: {error}"
            ) from error

        return documents

    def _load_docx(self, path: Path) -> List[Document]:
        try:
            doc = DocxDocument(path)

            paragraphs = [
                paragraph.text
                for paragraph in doc.paragraphs
                if paragraph.text.strip()
            ]

            text = "\n".join(paragraphs)

            if not text.strip():
                return []

            return [
                Document(
                    page_content=text,
                    metadata=self._metadata(path, "docx")
                )
            ]

        except Exception as error:
            raise RuntimeError(
                f"Failed to load DOCX {path}: {error}"
            ) from error

    def _load_txt(self, path: Path) -> List[Document]:
        try:
            text = path.read_text(encoding="utf-8")

            if not text.strip():
                return []

            return [
                Document(
                    page_content=text,
                    metadata=self._metadata(path, "txt")
                )
            ]

        except UnicodeDecodeError as error:
            raise RuntimeError(
                f"Unable to decode text file: {path}"
            ) from error

    def _load_html(self, path: Path) -> List[Document]:
        try:
            html = path.read_text(encoding="utf-8")
            soup = BeautifulSoup(html, "html.parser")

            for element in soup(
                ["script", "style", "noscript", "header", "footer"]
            ):
                element.decompose()

            text = soup.get_text(separator="\n", strip=True)

            if not text.strip():
                return []

            return [
                Document(
                    page_content=text,
                    metadata=self._metadata(path, "html")
                )
            ]

        except Exception as error:
            raise RuntimeError(
                f"Failed to load HTML {path}: {error}"
            ) from error

    def load_directory(self, directory: str) -> List[Document]:
        directory_path = Path(directory)

        if not directory_path.exists() or not directory_path.is_dir():
            raise NotADirectoryError(directory)

        documents = []

        for path in sorted(directory_path.rglob("*")):

            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    documents.extend(self.load(str(path)))
                    print(f"Loaded: {path.name}")

                except Exception as error:
                    print(f"Failed: {path.name} - {error}")

        return documents
