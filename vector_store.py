import json
import os
from sklearn.metrics.pairwise import cosine_similarity

from backend.chunker import chunk_text
from backend.embeddings import embedding_service


class VectorStore:
    def __init__(self):
        self.items = []

    def build_index(self, docs_path: str = "docs.json"):
        """
        Loads documents, chunks them, generates embeddings,
        and stores them in memory.
        """

        if not os.path.exists(docs_path):
            raise FileNotFoundError(f"{docs_path} not found")

        with open(docs_path, "r", encoding="utf-8") as file:
            documents = json.load(file)

        all_chunks = []

        for doc_index, document in enumerate(documents):
            title = document.get("title", f"Document {doc_index + 1}")
            content = document.get("content", "")

            chunks = chunk_text(content)

            for chunk_index, chunk in enumerate(chunks):
                all_chunks.append({
                    "title": title,
                    "content": chunk,
                    "chunk_id": f"doc_{doc_index}_chunk_{chunk_index}",
                    "source_document": doc_index
                })

        texts = [item["content"] for item in all_chunks]
        embeddings = embedding_service.embed_many(texts)

        self.items = []

        for item, embedding in zip(all_chunks, embeddings):
            self.items.append({
                **item,
                "embedding": embedding
            })

        print(f"Vector index created successfully. Total chunks: {len(self.items)}")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Converts user query into embedding,
        compares with document embeddings,
        and returns top-k similar chunks.
        """

        if not self.items:
            return []

        query_embedding = embedding_service.embed_text(query)

        results = []

        for item in self.items:
            score = cosine_similarity(
                [query_embedding],
                [item["embedding"]]
            )[0][0]

            results.append({
                "title": item["title"],
                "content": item["content"],
                "chunk_id": item["chunk_id"],
                "source_document": item["source_document"],
                "score": float(score)
            })

        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]


vector_store = VectorStore()