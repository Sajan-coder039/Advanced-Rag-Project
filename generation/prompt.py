
from typing import List
from langchain_core.documents import Document


class PromptBuilder:

    SYSTEM_PROMPT = """
You are a precise AI research assistant.

Answer questions using ONLY the provided context.

Rules:
1. Do not invent facts or information.
2. If the context does not contain the answer, say:
   "I don't have enough information in the provided documents."
3. Cite factual claims using source IDs, e.g. [S1].
4. Do not cite sources that do not support your claims.
5. Explain concepts clearly and accurately.
6. Distinguish facts from interpretations.
"""

    def build_context(self, documents: List[Document]):
        context_parts = []
        sources = []

        for index, doc in enumerate(documents, start=1):
            source_id = f"S{index}"
            metadata = doc.metadata or {}
            url = metadata.get("url")
            title = metadata.get("title") or metadata.get("file_name") or metadata.get("source", "Unknown")

            source = {
                "id": source_id,
                "source": metadata.get("source", "Unknown"),
                "file_name": metadata.get("file_name", metadata.get("source", "Unknown")),
                "file_type": metadata.get("file_type", "unknown"),
                "title": title,
                "url": url,
                "published_date": metadata.get("published_date"),
                "authors": metadata.get("authors"),
                "page": metadata.get("page", "Unknown"),
                "chunk_id": metadata.get("chunk_id"),
                "retrieval_method": metadata.get("retrieval_method"),
                "retrieval_score": metadata.get("retrieval_score"),
                "rerank_score": metadata.get("rerank_score"),
                "content": doc.page_content,
            }

            header = f"[{source_id}] ({title} | {url})" if url else f"[{source_id}]"
            context_parts.append(
                f"{header}\n{doc.page_content}"
            )

            sources.append(source)

        context = "\n\n".join(context_parts)

        return context, sources

    def build_prompt(
        self,
        query: str,
        documents: List[Document],
        history: str = "",
    ):

        context, sources = self.build_context(documents)

        prompt = f"""
{self.SYSTEM_PROMPT}

Conversation history:
{history if history else "No previous conversation."}

Retrieved context:
{context}

Question:
{query}

Answer:
"""

        return prompt, sources
