from unittest.mock import patch

import pytest

pytest.importorskip("vespa")

from vectordb_bench.backend.clients.vespa.config import VespaFtsConfig, VespaHNSWConfig
from vectordb_bench.backend.clients.vespa.vespa import Vespa, application


def test_dense_search_reuses_session_and_preserves_request():
    with patch.object(Vespa, "deploy_http"), patch.object(application, "Vespa") as factory:
        db = Vespa(2, {"url": "http://localhost", "port": 8080}, collection_name="docs")
        app = factory.return_value
        session = app.syncio.return_value
        query = session.__enter__.return_value.query
        query.return_value.get_json.return_value = {"root": {"children": [{"fields": {"id": i}} for i in (9, 4)]}}
        with db.init():
            assert db.insert_embeddings([[0.1, 0.2]], [9]) == (1, None)
            app.feed_iterable.assert_called_once()
            for _ in range(2):
                assert db.search_embedding([0.1, 0.2], k=2, filters={"id": 3}) == [9, 4]
            assert "_query_client" not in db.__getstate__()
        app.syncio.assert_called_once_with(compress=False)
        session.__exit__.assert_called_once_with(None, None, None)
        assert query.call_count == 2
        assert query.call_args.args[0] == {
            "yql": "select id from docs where {targetHits: 2, hnsw.exploreAdditionalHits: 98}"
            "nearestNeighbor(embedding, query_embedding) and id >= 3",
            "input.query(query_embedding)": [0.1, 0.2],
            "ranking": "none",
        }
        query.side_effect = RuntimeError("search failed")
        with pytest.raises(RuntimeError, match="search failed"), db.init():
            db.search_embedding([0.1, 0.2])
        assert session.__exit__.call_count == 2
        assert db._query_client is None


@pytest.mark.parametrize("config", [VespaFtsConfig(), VespaHNSWConfig(quantization_type="binary")])
def test_other_searches_keep_default_transport(config: VespaFtsConfig | VespaHNSWConfig):
    with patch.object(Vespa, "deploy_http"), patch.object(application, "Vespa") as factory:
        db = Vespa(8, {"url": "http://localhost", "port": 8080}, config)
        with db.init():
            if db._is_fts:
                db.search_documents("test")
            else:
                db.search_embedding([0.1] * 8)
        factory.return_value.query.assert_called_once()
        factory.return_value.syncio.assert_not_called()
