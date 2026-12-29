from typing import Any

import ujson


def elastic_knn_serializer():
    from elasticsearch.serializer import JsonSerializer

    class KnnSerializer(JsonSerializer):
        def json_dumps(self, data: Any) -> bytes:
            if isinstance(data, dict) and "knn" in data:
                text = ujson.dumps(data, default=self.default, ensure_ascii=False, escape_forward_slashes=False)
                return text.encode()
            return super().json_dumps(data)

    return KnnSerializer()


def opensearch_knn_serializer():
    from opensearchpy.serializer import JSONSerializer

    class KnnSerializer(JSONSerializer):
        def dumps(self, data: Any) -> str:
            query = data.get("query") if isinstance(data, dict) else None
            if isinstance(query, dict) and "knn" in query:
                return ujson.dumps(data, default=self.default, ensure_ascii=False, escape_forward_slashes=False)
            return super().dumps(data)

    return KnnSerializer()


def build_fts_index_param(bm25_k1: float | None, bm25_b: float | None) -> dict:
    text_mapping = {"type": "text"}
    if bm25_k1 is not None or bm25_b is not None:
        text_mapping["similarity"] = "vdbbench_bm25"
    return {
        "properties": {
            "doc_id": {"type": "keyword"},
            "filter_id": {"type": "long"},
            "text": text_mapping,
        },
    }


def build_bm25_similarity_settings(bm25_k1: float | None, bm25_b: float | None) -> dict:
    if bm25_k1 is None and bm25_b is None:
        return {}

    bm25_settings = {"type": "BM25"}
    if bm25_k1 is not None:
        bm25_settings["k1"] = bm25_k1
    if bm25_b is not None:
        bm25_settings["b"] = bm25_b
    return {"similarity": {"vdbbench_bm25": bm25_settings}}
