# ruff: noqa: PLC0415
import json
from unittest.mock import patch

import numpy as np
import pytest
import ujson


@pytest.mark.parametrize("backend", ["elastic", "aws", "oss"])
def test_only_knn_requests_use_fast_json(backend: str):
    if backend == "elastic":
        pytest.importorskip("elasticsearch")
        from elasticsearch.serializer import JsonSerializer

        from vectordb_bench.backend.clients.elastic_cloud.elastic_cloud import ElasticCloud

        db = object.__new__(ElasticCloud)
        default = JsonSerializer()
    else:
        pytest.importorskip("opensearchpy.serializer")
        from opensearchpy.serializer import JSONSerializer

        from vectordb_bench.backend.clients.aws_opensearch.aws_opensearch import AWSOpenSearch
        from vectordb_bench.backend.clients.oss_opensearch.oss_opensearch import OSSOpenSearch

        db = object.__new__(AWSOpenSearch if backend == "aws" else OSSOpenSearch)
        default = JSONSerializer()

    db.db_config = {"hosts": ["http://localhost:9200"]}
    vector = np.array([0.1, -0.02, 1e-10], dtype=np.float32).tolist()
    clause = {"k": 2, "filter": {"term": {"label": "树/木"}}}
    if backend == "elastic":
        body = {"knn": dict(clause, field="embedding", query_vector=vector)}
    else:
        body = {"query": {"knn": {"embedding": dict(clause, vector=vector)}}}
    with db.init(), patch.object(ujson, "dumps", wraps=ujson.dumps) as dumps:
        transport = db.client.transport
        if backend == "elastic":
            serializer = transport.serializers.get_serializer("application/vnd.elasticsearch+json")
        else:
            serializer = transport.serializer
        assert json.loads(serializer.dumps(body)) == json.loads(default.dumps(body))
        for other in ({"query": {"match": {"text": "hello"}}}, '{"index":{}}\n', {"id": np.int64(7)}):
            assert serializer.dumps(other) == default.dumps(other)
        assert dumps.call_count == 1
