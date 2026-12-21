import sys
import tomllib
import types
from pathlib import Path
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
from vectordb_bench.backend.clients.dragonfly.dragonfly import Dragonfly, _is_missing_index_error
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
    kwargs.setdefault("drop_old", True)
    case_config = kwargs.pop("case_config", None) or DragonflyHNSWConfig()
    with patch("redis.Redis", return_value=conn):
        return Dragonfly(dim=kwargs.pop("dim", 4), db_config=DB_CONFIG, db_case_config=case_config, **kwargs)


def missing_index_conn() -> MagicMock:
    import redis

    conn = MagicMock()

    def execute(*args):
        if args[0] == "FT.INFO":
            raise redis.exceptions.ResponseError(f"{args[1]}: no such index")
        return b"OK"

    conn.execute_command.side_effect = execute
    conn.scan_iter.return_value = iter([])
    return conn


def index_info(*, dim="4", metric="COSINE", m="16", ef_construction="200", label=False) -> list:
    """An FT.INFO reply shaped like Dragonfly v2.1.0's (RESP2, flat lists of bytes)."""
    attributes = [[b"identifier", b"metadata", b"attribute", b"metadata", b"type", b"NUMERIC"]]
    if label:
        attributes.append([b"identifier", b"label", b"attribute", b"label", b"type", b"TAG", b"SEPARATOR", b","])
    attributes.append(
        [
            b"identifier", b"vector", b"attribute", b"vector", b"type", b"VECTOR",
            b"algorithm", b"HNSW", b"data_type", b"FLOAT32",
            b"dim", dim.encode(), b"distance_metric", metric.encode(),
            b"initial_cap", b"1000", b"M", m.encode(),
            b"ef_construction", ef_construction.encode(), b"ef_runtime", b"10", b"epsilon", b"0.01",
        ]
    )  # fmt: skip
    return [b"index_name", b"vdbbench_dragonfly", b"attributes", attributes, b"num_docs", 0]


def conn_with_info(reply) -> MagicMock:
    conn = MagicMock()

    def execute(*args):
        if args[0] == "FT.INFO":
            if isinstance(reply, Exception):
                raise reply
            return reply
        return b"OK"

    conn.execute_command.side_effect = execute
    conn.scan_iter.return_value = iter([])
    return conn


def command_names(conn: MagicMock) -> list[str]:
    return [c.args[0] for c in conn.execute_command.call_args_list]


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
    make_client(conn, with_scalar_labels=True, drop_old=True)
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


def test_skip_load_reuses_matching_index_without_touching_it():
    conn = conn_with_info(index_info())
    make_client(conn, drop_old=False)
    assert command_names(conn) == ["FT.INFO"]
    conn.scan_iter.assert_not_called()
    conn.unlink.assert_not_called()


def test_skip_load_fails_when_index_is_missing():
    conn = missing_index_conn()
    with pytest.raises(ValueError, match="does not exist"):
        make_client(conn, drop_old=False)
    assert "FT.CREATE" not in command_names(conn)


@pytest.mark.parametrize(
    ("reply", "case_config", "dim", "expected"),
    [
        (index_info(metric="L2"), DragonflyHNSWConfig(), 4, "distance_metric: index has L2, config wants COSINE"),
        (index_info(m="16"), DragonflyHNSWConfig(M=32), 4, "m: index has 16, config wants 32"),
        (index_info(ef_construction="100"), DragonflyHNSWConfig(), 4, "ef_construction: index has 100"),
        (index_info(dim="8"), DragonflyHNSWConfig(), 4, "dim: index has 8, config wants 4"),
    ],
)
def test_skip_load_fails_when_index_does_not_match_config(reply, case_config, dim, expected):
    conn = conn_with_info(reply)
    with pytest.raises(ValueError, match="does not match the run config") as exc:
        make_client(conn, drop_old=False, case_config=case_config, dim=dim)
    assert expected in str(exc.value)
    assert "FT.CREATE" not in command_names(conn)


def test_skip_load_keeps_query_time_ef_adjustable():
    conn = conn_with_info(index_info())
    make_client(conn, drop_old=False, case_config=DragonflyHNSWConfig(ef=500))


def test_skip_load_requires_label_field_when_scalar_labels_enabled():
    with pytest.raises(ValueError, match="label"):
        make_client(conn_with_info(index_info()), drop_old=False, with_scalar_labels=True)
    make_client(conn_with_info(index_info(label=True)), drop_old=False, with_scalar_labels=True)


def test_denied_index_lookup_never_cleans_up():
    import redis

    denied = redis.exceptions.ResponseError("NOPERM this user has no permissions to run the 'ft.info' command")
    for drop_old in (True, False):
        conn = conn_with_info(denied)
        conn.scan_iter.return_value = iter([b"vdbbench_dragonfly:1"])
        with pytest.raises(redis.exceptions.ResponseError, match="NOPERM"):
            make_client(conn, drop_old=drop_old)
        conn.scan_iter.assert_not_called()
        conn.unlink.assert_not_called()
        assert "FT.DROPINDEX" not in command_names(conn)
        assert "FT.CREATE" not in command_names(conn)


def test_drop_old_on_confirmed_missing_index_still_cleans_up_keys():
    conn = missing_index_conn()
    conn.scan_iter.return_value = iter([b"vdbbench_dragonfly:1"])
    make_client(conn, drop_old=True)
    conn.unlink.assert_called_once_with(b"vdbbench_dragonfly:1")
    assert "FT.DROPINDEX" not in command_names(conn)
    assert "FT.CREATE" in command_names(conn)


def test_only_missing_index_messages_count_as_missing():
    import redis

    for message in ("vdbbench_dragonfly: no such index", "Unknown Index name"):
        assert _is_missing_index_error(redis.exceptions.ResponseError(message))
    for message in ("NOPERM this user has no permissions to run the 'ft.info' command", "LOADING Dragonfly is loading"):
        assert not _is_missing_index_error(redis.exceptions.ResponseError(message))


def test_dragonfly_extra_requires_redis_5():
    pyproject = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert pyproject["project"]["optional-dependencies"]["dragonfly"] == ["redis>=5.0.0"]
