import sys
import types
from unittest.mock import MagicMock, patch

try:
    import redis  # noqa: F401
except ImportError:
    _redis = types.ModuleType("redis")
    _redis_exceptions = types.ModuleType("redis.exceptions")

    class _ResponseError(Exception):
        pass

    _redis_exceptions.ResponseError = _ResponseError
    _redis.exceptions = _redis_exceptions
    _redis.Redis = MagicMock
    sys.modules["redis"] = _redis
    sys.modules["redis.exceptions"] = _redis_exceptions

import numpy as np
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType
from vectordb_bench.backend.clients.dragonfly import cli as dragonfly_cli
from vectordb_bench.backend.clients.dragonfly.config import DragonflyConfig, DragonflyHNSWConfig
from vectordb_bench.backend.clients.dragonfly.dragonfly import Dragonfly
from vectordb_bench.backend.filter import IntFilter, LabelFilter, non_filter

DB_CONFIG = {
    "host": "localhost",
    "port": 6379,
    "password": None,
    "ssl": False,
    "request_timeout_s": 5.0,
    "collection_name": "vdbbench_dragonfly",
}


def make_client(conn: MagicMock, **kwargs) -> Dragonfly:
    with patch("redis.Redis", return_value=conn):
        return Dragonfly(dim=4, db_config=DB_CONFIG, db_case_config=DragonflyHNSWConfig(), **kwargs)


def missing_index_conn() -> MagicMock:
    import redis

    conn = MagicMock()

    def execute(*args):
        if args[0] == "FT.INFO":
            raise redis.exceptions.ResponseError("Unknown Index name")
        return b"OK"

    conn.execute_command.side_effect = execute
    conn.scan_iter.return_value = iter([])
    return conn


def test_db_resolves():
    assert DB.Dragonfly.value == "Dragonfly"
    assert DB.Dragonfly.init_cls is Dragonfly
    assert DB.Dragonfly.config_cls is DragonflyConfig
    assert DB.Dragonfly.case_config_cls() is DragonflyHNSWConfig


def test_config_defaults_and_validation():
    config = DragonflyConfig(db_label="t", host="localhost")
    assert config.to_dict()["port"] == 6379
    assert config.to_dict()["ssl"] is False
    with pytest.raises(ValidationError):
        DragonflyConfig(db_label="t", host="localhost", collection_name="bad name")


def test_metric_mapping():
    assert DragonflyHNSWConfig().index_param()["metric_type"] == "COSINE"
    assert DragonflyHNSWConfig(metric_type=MetricType.L2).index_param()["metric_type"] == "L2"
    with pytest.raises(ValueError, match="Unsupported metric type"):
        DragonflyHNSWConfig(metric_type=MetricType.HAMMING).index_param()


def test_creates_hnsw_index_with_prefix():
    conn = missing_index_conn()
    make_client(conn, drop_old=True)
    create = next(c.args for c in conn.execute_command.call_args_list if c.args[0] == "FT.CREATE")
    assert create[1] == "vdbbench_dragonfly"
    assert create[create.index("PREFIX") + 2] == "vdbbench_dragonfly:"
    assert "HNSW" in create
    assert create[create.index("DIM") + 1] == "4"
    assert "label" not in create


def test_label_field_only_with_scalar_labels():
    conn = missing_index_conn()
    make_client(conn, with_scalar_labels=True)
    create = next(c.args for c in conn.execute_command.call_args_list if c.args[0] == "FT.CREATE")
    assert create[create.index("label") + 1] == "TAG"


def test_drop_old_removes_index_and_prefixed_keys():
    conn = MagicMock()
    conn.execute_command.return_value = b"OK"
    conn.scan_iter.return_value = iter([b"vdbbench_dragonfly:1", b"vdbbench_dragonfly:2"])
    make_client(conn, drop_old=True)
    names = [c.args[0] for c in conn.execute_command.call_args_list]
    assert "FT.DROPINDEX" in names
    conn.scan_iter.assert_called_once()
    assert conn.scan_iter.call_args.kwargs["match"] == "vdbbench_dragonfly:*"
    conn.unlink.assert_called_once_with(b"vdbbench_dragonfly:1", b"vdbbench_dragonfly:2")


def test_insert_embeddings_writes_prefixed_hashes():
    conn = MagicMock()
    conn.execute_command.return_value = b"OK"
    client = make_client(conn)
    pipe = conn.pipeline.return_value
    with patch("redis.Redis", return_value=conn), client.init():
        count, err = client.insert_embeddings([[0.1, 0.2, 0.3, 0.4]] * 3, [7, 8, 9])
    assert (count, err) == (3, None)
    keys = [c.args[0] for c in pipe.hset.call_args_list]
    assert keys == ["vdbbench_dragonfly:7", "vdbbench_dragonfly:8", "vdbbench_dragonfly:9"]
    mapping = pipe.hset.call_args_list[0].kwargs["mapping"]
    assert mapping["metadata"] == "7"
    assert mapping["vector"] == np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32).tobytes()


def test_insert_requires_labels_when_enabled():
    conn = MagicMock()
    client = make_client(conn, with_scalar_labels=True)
    with patch("redis.Redis", return_value=conn), client.init(), pytest.raises(ValueError, match="Scalar labels"):
        client.insert_embeddings([[0.0] * 4], [1])


def test_insert_returns_error_instead_of_raising():
    conn = MagicMock()
    conn.pipeline.return_value.execute.side_effect = RuntimeError("boom")
    client = make_client(conn)
    with patch("redis.Redis", return_value=conn), client.init():
        count, err = client.insert_embeddings([[0.0] * 4], [1])
    assert count == 0
    assert isinstance(err, RuntimeError)


def test_search_builds_knn_query_and_parses_ids():
    conn = MagicMock()
    conn.execute_command.return_value = [2, b"vdbbench_dragonfly:7", b"vdbbench_dragonfly:3"]
    client = make_client(conn)
    with patch("redis.Redis", return_value=conn), client.init():
        ids = client.search_embedding([0.0, 1.0, 0.0, 0.0], k=2)
    assert ids == [7, 3]
    args = conn.execute_command.call_args.args
    assert args[:2] == ("FT.SEARCH", "vdbbench_dragonfly")
    assert args[2] == "*=>[KNN 2 @vector $vec EF_RUNTIME 10]"
    assert "NOCONTENT" in args
    assert args[args.index("DIALECT") + 1] == 2


def test_prepare_filter():
    client = make_client(missing_index_conn())
    assert client.filter_supported(non_filter)
    assert client.filter_supported(IntFilter(filter_rate=0.5, int_value=42))
    assert client.filter_supported(LabelFilter(label_percentage=0.1))
    client.prepare_filter(IntFilter(filter_rate=0.5, int_value=42))
    assert client.filter_query == "@metadata:[42 +inf]"
    client.prepare_filter(LabelFilter(label_percentage=0.1))
    assert client.filter_query == "@label:{label_10p}"
    client.prepare_filter(non_filter)
    assert client.filter_query == "*"


@pytest.mark.parametrize(
    ("percentage", "expected"),
    [
        (0.001, "@label:{label_0\\.1p}"),
        (0.002, "@label:{label_0\\.2p}"),
        (0.005, "@label:{label_0\\.5p}"),
    ],
)
def test_label_filter_escapes_sub_one_percent_labels(percentage, expected):
    client = make_client(MagicMock(), with_scalar_labels=True)
    client.prepare_filter(LabelFilter(label_percentage=percentage))
    assert client.filter_query == expected


def test_cli_passes_config():
    with patch.object(dragonfly_cli, "run") as run:
        result = CliRunner().invoke(
            dragonfly_cli.Dragonfly,
            ["--host", "localhost", "--port", "6380", "--m", "32", "--ef-construction", "128", "--ef-runtime", "64"],
        )
    assert result.exit_code == 0, repr(result.exception)
    kwargs = run.call_args.kwargs
    assert kwargs["db"] is DB.Dragonfly
    assert kwargs["db_config"].port == 6380
    assert kwargs["db_config"].ssl is False
    assert kwargs["db_case_config"].index_param()["params"] == {"M": 32, "efConstruction": 128}
    assert kwargs["db_case_config"].search_param()["params"]["ef"] == 64
