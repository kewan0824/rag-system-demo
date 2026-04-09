import os
import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, SearchParams


class VectorStore:
    def __init__(self, vector_size: int):
        self.url = os.getenv("QDRANT_URL", "http://qdrant:6333")
        self.collection = os.getenv("QDRANT_COLLECTION", "legal_finance_chunks")
        self.client = QdrantClient(url=self.url)

        self._ensure_collection(vector_size)

    def _ensure_collection(self, vector_size: int):
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    def upsert(self, vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        points = []
        for v, p in zip(vectors, payloads):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=v,
                    payload=p
                )
            )
        self.client.upsert(collection_name=self.collection, points=points)

    def count(self) -> int:
        res = self.client.count(collection_name=self.collection, exact=True)
        return int(res.count)

    def search(self, vector, limit=5):
        return self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=limit,
            with_payload=True,
            search_params=SearchParams(hnsw_ef=128, exact=False),
        )