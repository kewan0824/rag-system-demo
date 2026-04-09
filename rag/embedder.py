import os
from typing import List
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    Embedding wrapper with:
    - stronger default model for retrieval
    - optional E5-style query/passsage prefixes
    - normalization enabled by default for cosine search
    """

    def __init__(self):
        self.model_name = os.getenv("EMBED_MODEL", "intfloat/e5-large-v2").strip()
        self.batch_size = int(os.getenv("EMBED_BATCH_SIZE", "16"))
        self.normalize = os.getenv("EMBED_NORMALIZE", "true").lower() == "true"

        # E5 models benefit from query:/passage: formatting
        self.use_e5_format = "e5" in self.model_name.lower()

        self._model = SentenceTransformer(self.model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _prepare_texts(self, texts: List[str], is_query: bool = False) -> List[str]:
        cleaned = [t.strip() if isinstance(t, str) else "" for t in texts]

        if self.use_e5_format:
            prefix = "query: " if is_query else "passage: "
            return [prefix + t for t in cleaned]

        return cleaned

    def embed(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        prepared = self._prepare_texts(texts, is_query=is_query)
        vecs = self._model.encode(
            prepared,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text], is_query=True)[0]

    def embed_passages(self, texts: List[str]) -> List[List[float]]:
        return self.embed(texts, is_query=False)