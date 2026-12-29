from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

pytest.importorskip("pinecone")

from vectordb_bench.backend.clients.pinecone import cli
from vectordb_bench.backend.clients.pinecone.pinecone import Pinecone
from vectordb_bench.backend.filter import LabelFilter
from vectordb_bench.backend.payload import PayloadProfile


def test_grpc_search_is_opt_in_and_keeps_rest_lsn_checks():
    args = ["--index-name", "idx", "--api-key", "test"]
    with patch.object(cli, "run") as run:
        for enabled in (False, True):
            result = CliRunner().invoke(cli.Pinecone, args + (["--grpc-search"] if enabled else []))
            assert result.exit_code == 0, result.output
            config = run.call_args.kwargs["db_config"].to_dict()
            assert config["grpc_search"] is enabled

    with patch("pinecone.Pinecone") as factory, patch("time.sleep") as sleep:
        pc = factory.return_value
        rest = pc.Index.return_value
        rest.host = "https://audit.invalid"
        rest.describe_index_stats.return_value = {"total_vector_count": 1}
        rest.upsert.return_value._response_info = {"raw_headers": {"x-pinecone-request-lsn": "7"}}
        rest.query.return_value._response_info = {"raw_headers": {"x-pinecone-max-indexed-lsn": "6"}}
        grpc = pc.index.return_value.__enter__.return_value
        limited = RuntimeError("rate limited")
        limited.status_code = 429
        hit = SimpleNamespace(id="5")
        grpc.query.side_effect = [limited, SimpleNamespace(matches=[hit]), SimpleNamespace(matches=[])]
        db = Pinecone(1, config, None)
        with db.init():
            assert db.insert_embeddings([[0.1]], [5]) == (1, None)
            assert not db.poll_insert_readiness(1)["fully_searchable"]
            db.prepare_filter(LabelFilter(label_percentage=0.01))
            assert db.search_embedding([0.1], k=1, tenant="a", payload_profile=PayloadProfile.VECTOR) == [5]
            sleep.assert_called_once()
            assert grpc.query.call_args_list[0] == grpc.query.call_args_list[1]
            grpc.query.assert_called_with(
                top_k=1,
                vector=[0.1],
                namespace="vdbbench_mt_a",
                filter={"label": {"$eq": "label_1p"}},
                include_metadata=False,
                include_values=True,
            )
            assert db.search_embedding([0.1], payload_profile=PayloadProfile.SCALAR_LABEL) == []
            assert grpc.query.call_args.kwargs["include_metadata"]
            assert not grpc.query.call_args.kwargs["include_values"]
            assert {"index", "_grpc_index"}.isdisjoint(db.__getstate__())
        pc.index.assert_called_once_with(host=rest.host, grpc=True)
        pc.index.return_value.__exit__.assert_called_once()
        rest.query.assert_called_once()
