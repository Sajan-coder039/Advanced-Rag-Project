
import os
from typing import Any, Iterator, Optional

from langchain_core.messages import HumanMessage


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (string or structured blocks) to plain text."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if text:
                    parts.append(text)
        return "".join(parts)

    return str(content) if content is not None else ""


def create_llm(
    provider: str = "groq",
    model_name: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
):
    """Instantiate a LangChain chat model for Groq or Google Gemini."""
    normalized = provider.strip().lower()

    if normalized == "groq":
        from langchain_groq import ChatGroq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY is missing. Set it in .env or environment.")
        return ChatGroq(
            model=model_name or "openai/gpt-oss-120b",
            temperature=temperature,
            api_key=key,
            max_retries=2,
        )

    if normalized in {"google", "gemini"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY is missing. Set it in .env or environment.")
        return ChatGoogleGenerativeAI(
            model=model_name or "gemini-3.5-flash-lite",
            temperature=temperature,
            google_api_key=key,
            max_retries=2,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}. Choose 'groq' or 'google'.")


class AnswerGenerator:

    def __init__(self, llm):
        self.llm = llm

    def generate(self, prompt: str) -> str:
        response = self.llm.invoke(
            [HumanMessage(content=prompt)]
        )

        return _extract_text(response.content)

    def stream(self, prompt: str) -> Iterator[str]:
        for chunk in self.llm.stream(
            [HumanMessage(content=prompt)]
        ):
            text = _extract_text(chunk.content)
            if text:
                yield text
