import pytest
from langchain_core.documents import Document

from ingestion.chunker import DocumentChunker
from ingestion.cleaner import TextCleaner
from ingestion.loader import DocumentLoader


def test_text_cleaner_normalizes_whitespace_and_null_bytes():
    cleaner = TextCleaner()
    raw = "Hello\x00   world\r\n\r\n\r\n\r\nLine\t\t2  "
    cleaned = cleaner.clean_text(raw)
    assert cleaned == "Hello world\n\nLine 2"


def test_text_cleaner_skips_empty_documents():
    cleaner = TextCleaner()
    docs = [
        Document(page_content="   \n\t ", metadata={"source": "empty.txt"}),
        Document(page_content="Valid text", metadata={"source": "valid.txt"}),
    ]
    cleaned = cleaner.clean_documents(docs)
    assert len(cleaned) == 1
    assert cleaned[0].page_content == "Valid text"


def test_document_chunker_assigns_chunk_metadata():
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
    doc = Document(page_content="Sentence one. " * 20, metadata={"source": "sample.txt"})
    chunks = chunker.split_documents([doc])

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_id"] == idx
        assert chunk.metadata["chunk_length"] == len(chunk.page_content)
        assert len(chunk.page_content) <= 100


def test_document_loader_txt_and_html(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Machine learning foundations.", encoding="utf-8")

    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><script>bad()</script></head><body><h1>Title</h1><p>Neural nets.</p></body></html>",
        encoding="utf-8",
    )

    loader = DocumentLoader()
    loaded = loader.load_directory(str(tmp_path))

    assert len(loaded) == 2
    by_type = {doc.metadata["file_type"]: doc for doc in loaded}
    assert "Machine learning foundations." in by_type["txt"].page_content
    assert "Neural nets." in by_type["html"].page_content
    assert "bad()" not in by_type["html"].page_content


def test_document_loader_rejects_unsupported_extension(tmp_path):
    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"123")
    loader = DocumentLoader()

    with pytest.raises(ValueError, match="Unsupported format"):
        loader.load(str(bad_file))
