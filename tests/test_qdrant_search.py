from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient, grpc
from qdrant_client.conversions.conversion import GrpcToRest
from qdrant_client.qdrant_remote import QdrantRemote

from vectordb_bench.backend.clients.qdrant_cloud import cli as cloud_cli
from vectordb_bench.backend.clients.qdrant_cloud.config import QdrantIndexConfig
from vectordb_bench.backend.clients.qdrant_cloud.qdrant_cloud import QdrantCloud
from vectordb_bench.backend.clients.qdrant_local import cli as local_cli
from vectordb_bench.backend.clients.qdrant_local.config import QdrantLocalIndexConfig
from vectordb_bench.backend.clients.qdrant_local.qdrant_local import QdrantLocal
from vectordb_bench.backend.filter import LabelFilter


@pytest.mark.parametrize("local", [True, False])
def test_qdrant_grpc_port(local: bool):
    module, command = (local_cli, local_cli.QdrantLocal) if local else (cloud_cli, cloud_cli.QdrantCloud)
    url = "http://localhost:6333"

    def config(*args):
        with patch.object(module, "run") as run:
            result = CliRunner().invoke(command, ["--url", url, *args])
            assert result.exit_code == 0, result.output
            return run.call_args.kwargs["db_config"].to_dict()

    assert config() == {"url": url}
    assert config("--grpc-port", "7001") == {"url": url, "prefer_grpc": True, "grpc_port": 7001}
    if not local:
        keyed = {"url": url, "api_key": "test", "prefer_grpc": True}
        assert config("--api-key", "test") == keyed
        assert config("--api-key", "test", "--grpc-port", "7001") == {**keyed, "grpc_port": 7001}


@pytest.mark.skipif(not hasattr(QdrantRemote, "DEFAULT_GRPC_TIMEOUT"), reason="older SDK uses query_points")
@pytest.mark.parametrize("local", [True, False])
def test_qdrant_raw_ids_match_sdk_request_and_deadline(monkeypatch: pytest.MonkeyPatch, local: bool):
    options = {"prefer_grpc": True, "check_compatibility": False, "timeout": 11}
    monkeypatch.setattr(QdrantClient, "get_collection", Mock())
    stub = Mock()
    monkeypatch.setattr(QdrantRemote, "grpc_points", stub)
    stub.Query.return_value = grpc.QueryResponse(result=[grpc.ScoredPoint(id=grpc.PointId(num=i)) for i in (7, 0, 4)])
    if local:
        db = QdrantLocal(2, options, QdrantLocalIndexConfig(hnsw_ef=64))
        kwargs = {"filters": {"id": -1}}
    else:
        db = QdrantCloud(2, options, QdrantIndexConfig(use_rescore=True))
        db.prepare_filter(LabelFilter(label_percentage=0.01))
        kwargs = {"timeout": 7}

    with db.init():
        with patch.object(GrpcToRest, "convert_scored_point", side_effect=AssertionError):
            assert db.search_embedding([0.2, 0.4], 3, **kwargs) == [7, 0, 4]
            request = stub.Query.call_args
            assert request.args[0].filter.must[0].field.key == ("pk" if local else "label")
            assert request.kwargs["timeout"] == (11 if local else 7)
            assert request.args[0].with_payload.enable is local
            stub.Query.return_value = grpc.QueryResponse()
            assert db.search_embedding([0.2, 0.4], 3, **kwargs) == []
        monkeypatch.delattr(QdrantRemote, "DEFAULT_GRPC_TIMEOUT")
        with patch.object(GrpcToRest, "convert_scored_point", wraps=GrpcToRest.convert_scored_point) as convert:
            stub.Query.return_value = grpc.QueryResponse(result=[grpc.ScoredPoint(id=grpc.PointId(num=0))])
            assert db.search_embedding([0.2, 0.4], 3, **kwargs) == [0]
            convert.assert_called_once()
        assert stub.Query.call_args == request
