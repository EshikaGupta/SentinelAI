from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app import vector_store as vector_store_module


class FixedDimensionEmbeddings(Embeddings):
    def __init__(self, dimensions: int):
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dimensions for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * self.dimensions


def test_new_embedding_collection_preserves_legacy_collection(tmp_path, monkeypatch):
    legacy_store = Chroma(
        collection_name="sentinel_documents",
        embedding_function=FixedDimensionEmbeddings(384),
        persist_directory=str(tmp_path),
    )
    legacy_store.add_texts(["legacy document"], ids=["legacy-id"])

    monkeypatch.setattr(vector_store_module, "PERSIST_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        vector_store_module,
        "_embeddings",
        FixedDimensionEmbeddings(768),
    )

    current_store = vector_store_module.get_vector_store()
    current_store.add_texts(["current document"], ids=["current-id"])

    assert current_store.get()["ids"] == ["current-id"]
    assert legacy_store.get()["ids"] == ["legacy-id"]
