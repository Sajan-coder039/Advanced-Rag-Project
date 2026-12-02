
from typing import List

import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


class EmbeddingModel:

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "auto",
        batch_size: int = 32,
        normalize_embeddings: bool = True
    ):

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device

        print(f"Loading embedding model: {model_name}")
        print(f"Using device: {self.device}")

        self.model = SentenceTransformer(
            model_name,
            device=self.device
        )

        if hasattr(self.model, "get_embedding_dimension"):
            self.dimension = self.model.get_embedding_dimension()
        else:
            self.dimension = (
                self.model.get_sentence_embedding_dimension()
            )

        print(f"Embedding dimension: {self.dimension}")

    def embed_texts(
        self,
        texts: List[str],
        show_progress_bar: bool = False
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError(
                "All input texts must be non-empty strings"
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar
        )

        return np.asarray(embeddings, dtype=np.float32)

    def embed_documents(
        self,
        documents: List[Document]
    ) -> np.ndarray:

        texts = [
            document.page_content
            for document in documents
        ]

        return self.embed_texts(texts)

    def embed_query(
        self,
        query: str
    ) -> np.ndarray:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        # Apply BGE retrieval instruction only for BGE family models
        if "bge" in self.model_name.lower():
            query = (
                "Represent this sentence for searching "
                "relevant passages: " + query
            )

        embedding = self.model.encode(
            query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.asarray(embedding, dtype=np.float32)

    def get_dimension(self) -> int:
        return self.dimension
