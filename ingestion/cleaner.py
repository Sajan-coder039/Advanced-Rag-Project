import re
import unicodedata
from typing import List

from langchain_core.documents import Document


class TextCleaner:

    def clean_text(self, text: str) -> str:

        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        # Normalize Unicode characters
        text = unicodedata.normalize("NFKC", text)

        # Remove null bytes
        text = text.replace("\x00", "")

        # Normalize line endings
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Remove excessive horizontal whitespace
        text = re.sub(r"[ \t]+", " ", text)

        # Remove spaces around line breaks
        text = re.sub(r" *\n *", "\n", text)

        # Limit excessive consecutive newlines
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def clean_documents(
        self,
        documents: List[Document]
    ) -> List[Document]:

        cleaned_documents = []

        for document in documents:

            cleaned_text = self.clean_text(
                document.page_content
            )

            if not cleaned_text:
                continue

            cleaned_documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata=document.metadata.copy()
                )
            )

        return cleaned_documents
