from unittest.mock import MagicMock

import pytest

pytest.importorskip("weaviate")

from vectordb_bench.backend.clients.weaviate_cloud.weaviate_cloud import WeaviateCloud


def test_weaviate_search_only_requests_keys():
    db = WeaviateCloud.__new__(WeaviateCloud)
    db.client = MagicMock()
    db.collection_name, db._scalar_field = "Bench", "key"
    query = db.client.query.get.return_value
    query.with_near_vector.return_value = query.with_limit.return_value = query.with_where.return_value = query
    query.do.side_effect = [{"data": {"Get": {"Bench": rows}}} for rows in ([{"key": 9}, {"key": 3}], [])]

    assert db.search_embedding([0.5], k=2) == [9, 3]
    db.client.query.get.assert_called_once_with("Bench", ["key"])
    query.with_near_vector.assert_called_once_with({"vector": [0.5]})
    query.with_limit.assert_called_once_with(2)
    assert db.search_embedding([0.5], filters={"id": 11}) == []
    query.with_where.assert_called_once_with({"path": "key", "operator": "GreaterThanEqual", "valueInt": 11})
    query.with_additional.assert_not_called()
    db.client.schema.exists.assert_not_called()
