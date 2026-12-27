from unittest.mock import Mock

import pytest

pytest.importorskip("qdrant_client")

from vectordb_bench.backend.clients.qdrant_local import qdrant_local
from vectordb_bench.backend.clients.qdrant_local.config import QdrantLocalIndexConfig


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch):
    client = Mock()
    monkeypatch.setattr(qdrant_local, "QdrantClient", Mock(return_value=client))
    db = qdrant_local.QdrantLocal(2, {}, QdrantLocalIndexConfig())
    with db.init():
        yield db


def test_qdrant_local_counts_short_final_batch(database: qdrant_local.QdrantLocal):
    size = qdrant_local.QDRANT_BATCH_SIZE + 1
    ids = list(range(size))
    assert database.insert_embeddings([[0.0, 1.0]] * size, ids) == (size, None)
    assert [i for call in database.client.upsert.call_args_list for i in call.kwargs["points"].ids] == ids


@pytest.mark.parametrize("restore_fails", [False, True])
def test_qdrant_local_resumes_after_failed_upsert(database: qdrant_local.QdrantLocal, restore_fails: bool):
    batch = qdrant_local.QDRANT_BATCH_SIZE
    vectors = [[0.0, 1.0]] * (batch + 1)
    ids = list(range(len(vectors)))
    failure = RuntimeError("upsert failed")
    database.client.upsert.side_effect = [None, failure, None]
    if restore_fails:
        database.client.update_collection.side_effect = [None, RuntimeError("restore failed"), None, None]

    inserted, error = database.insert_embeddings(vectors, ids)
    assert error is failure
    assert inserted == batch
    updates = database.client.update_collection.call_args_list
    assert [call.kwargs["optimizer_config"].indexing_threshold for call in updates] == [0, 100]

    # The serial runner retries only the suffix after the acknowledged prefix.
    assert database.insert_embeddings(vectors[inserted:], ids[inserted:]) == (1, None)
    assert database.client.upsert.call_args.kwargs["points"].ids == [batch]


def test_qdrant_local_reports_restore_error_after_successful_insert(database: qdrant_local.QdrantLocal):
    failure = RuntimeError("restore failed")
    database.client.update_collection.side_effect = [None, failure]
    assert database.insert_embeddings([[0.0, 1.0]], [7]) == (1, failure)
