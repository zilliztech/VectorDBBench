"""Offline unit tests for the PolarDB-X adapter."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import mysql.connector as mysql
import numpy as np
import pytest
from click.testing import CliRunner

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.polardbx import cli as cli_module
from vectordb_bench.backend.clients.polardbx.config import (
    DEFAULT_HNSW_CACHE_BYTES,
    PolarDBXConfig,
    PolarDBXHNSWConfig,
)
from vectordb_bench.backend.clients.polardbx.polardbx import PolarDBX
from vectordb_bench.backend.filter import IntFilter, LabelFilter, non_filter


@pytest.fixture
def make_db(monkeypatch):
    def factory(
        drop_old=True,
        with_scalar_labels=False,
        disabled=0,
        cache_limit=DEFAULT_HNSW_CACHE_BYTES,
        deny_global=False,
        resize_applies=True,
        version="8.0.32-X-Cluster-8.4.21",
        **options,
    ):
        conn, cursor = MagicMock(), MagicMock()
        cursor.description = []
        cursor.fetchall.return_value = []
        cursor.nextset.return_value = None
        state = SimpleNamespace(disabled=disabled, limit=cache_limit, assigned=0, cached=0)
        cursor.instance_state = state
        factory.last_cursor = cursor

        def execute(sql, params=None):
            if sql.startswith("SET GLOBAL"):
                if deny_global:
                    raise mysql.DatabaseError("denied", errno=1227)
                if "vidx_disabled" in sql:
                    state.disabled = 0
                elif resize_applies:
                    state.limit = params[0]

        def fetchone():
            call = cursor.execute.call_args
            sql = call.args[0]
            if sql == "SELECT VERSION()":
                return (version,)
            if sql == "SELECT @@GLOBAL.vidx_disabled":
                return (state.disabled,)
            if sql.startswith("SHOW GLOBAL STATUS"):
                name = call.args[1][0]
                return (name, state.limit if "limit" in name else state.assigned)
            if "SUM(DATA_BYTES)" in sql:
                return (state.cached,)
            return (0,)

        cursor.execute.side_effect = execute
        cursor.fetchone.side_effect = fetchone
        monkeypatch.setattr(PolarDBX, "_create_connection", lambda self: (conn, cursor))
        db = PolarDBX(
            dim=3,
            db_config=PolarDBXConfig(database="bench").to_dict(),
            db_case_config=PolarDBXHNSWConfig(metric_type=MetricType.L2, **options),
            drop_old=drop_old,
            with_scalar_labels=with_scalar_labels,
        )
        return db, conn, cursor

    return factory


def statements(cursor):
    return [call.args[0] for call in cursor.execute.call_args_list]


def test_db_registration_and_default_case_config_cls():
    assert DB.PolarDBX.config_cls is PolarDBXConfig
    assert DB.PolarDBX.init_cls is PolarDBX
    assert DB.PolarDBX.case_config_cls() is PolarDBXHNSWConfig
    assert DB.PolarDBX.case_config_cls(None) is PolarDBXHNSWConfig
    assert DB.PolarDBX.case_config_cls(IndexType.HNSW) is PolarDBXHNSWConfig
    assert DB.PolarDBX.case_config_cls("HNSW") is PolarDBXHNSWConfig


@pytest.mark.parametrize(
    "metric,expected",
    [
        (MetricType.L2, "euclidean"),
        (MetricType.COSINE, "cosine"),
        (MetricType.IP, "inner_product"),
        (MetricType.DP, "inner_product"),
    ],
)
def test_supported_distance_metrics(metric, expected):
    cfg = PolarDBXHNSWConfig(metric_type=metric)
    assert cfg.parse_metric() == expected
    assert cfg.index_param()["metric_type"] == expected
    assert cfg.search_param()["metric_type"] == expected


def test_config_validation_and_empty_password():
    cfg = PolarDBXConfig(password="", ssl=True)
    assert cfg.to_dict()["password"] == ""
    assert cfg.to_dict()["ssl_disabled"] is False
    assert PolarDBXConfig().to_dict()["ssl_disabled"] is True
    with pytest.raises(ValueError):
        PolarDBXConfig(user_name="")
    for bad in ({"M": 2}, {"ef_construction": 1001}, {"ef_search": 0}, {"insert_workers": 0}, {"wait_timeout": 0}):
        with pytest.raises(ValueError):
            PolarDBXHNSWConfig(**bad)


def test_cli_options_for_both_index_modes_and_ssl(monkeypatch):
    captured = {}
    monkeypatch.setattr(cli_module, "run", lambda **kw: captured.update(kw))

    res = CliRunner().invoke(
        cli_module.PolarDBXHNSW,
        [
            "--create-index-before-load",
            "--ssl",
            "--ddl-threads",
            "8",
            "--ddl-buffer-size",
            "4194304",
            "--wait-timeout",
            "17",
            "--preload",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["db_config"].ssl is True
    assert captured["db_config"].to_dict()["ssl_disabled"] is False
    cfg = captured["db_case_config"]
    assert cfg.post_load_index is False
    assert (cfg.ddl_threads, cfg.ddl_buffer_size, cfg.wait_timeout, cfg.preload) == (8, 4194304, 17, True)

    res_default = CliRunner().invoke(cli_module.PolarDBXHNSW, [])
    assert res_default.exit_code == 0, res_default.output
    assert captured["db_config"].ssl is False
    assert captured["db_case_config"].post_load_index is True
    assert captured["db_case_config"].hnsw_cache_size == DEFAULT_HNSW_CACHE_BYTES

    # Capacity and Streaming cases default to inline indexing unless explicitly overridden.
    for case_type in ("CapacityDim128", "StreamingPerformanceCase"):
        res_inline = CliRunner().invoke(cli_module.PolarDBXHNSW, ["--case-type", case_type])
        assert res_inline.exit_code == 0, res_inline.output
        assert captured["db_case_config"].post_load_index is False

    res_override = CliRunner().invoke(
        cli_module.PolarDBXHNSW, ["--case-type", "StreamingPerformanceCase", "--post-load-index"]
    )
    assert res_override.exit_code == 0, res_override.output
    assert captured["db_case_config"].post_load_index is True


def test_cleanup_scope_and_drop_old_false_does_not_create_table(make_db):
    _, conn, cursor = make_db(drop_old=True)
    sql = statements(cursor)
    assert any("DROP TABLE IF EXISTS" in s for s in sql)
    assert not any("DROP DATABASE" in s or "FLUSH TABLES" in s for s in sql)
    conn.close.assert_called_once()
    cursor.close.assert_called_once()

    _, conn2, cursor2 = make_db(drop_old=False)
    assert statements(cursor2) == []
    conn2.close.assert_not_called()


def test_table_schema_creates_labels_index_only_when_needed(make_db):
    _, _, cursor_no_label = make_db(drop_old=True, with_scalar_labels=False)
    create_no_label = next(s for s in statements(cursor_no_label) if "CREATE TABLE" in s)
    assert "idx_labels" not in create_no_label
    assert "labels" not in create_no_label

    _, _, cursor_with_label = make_db(drop_old=True, with_scalar_labels=True)
    create_with_label = next(s for s in statements(cursor_with_label) if "CREATE TABLE" in s)
    assert "labels VARCHAR(64)" in create_with_label
    assert "KEY idx_labels (labels)" in create_with_label


def test_inline_vs_post_load_index_and_errno_1061(make_db):
    _, _, cursor_inline = make_db(drop_old=True, post_load_index=False, ddl_threads=4, cache_limit=8 * 1024**3)
    inline_sql = statements(cursor_inline)
    assert any("ADD VECTOR INDEX" in s for s in inline_sql)
    # _prepare_instance should only run once during inline table+index creation.
    assert inline_sql.count("SELECT @@GLOBAL.vidx_disabled") == 1
    # Omitted ddl_buffer_size defaults to effective pool limit (8 GiB) without mutating case_config.
    assert any(
        c.args[0] == "SET SESSION vidx_hnsw_ddl_buffer_size = %s" and c.args[1] == (8 * 1024**3,)
        for c in cursor_inline.execute.call_args_list
    )

    db, _, cursor = make_db(drop_old=True, post_load_index=True)
    assert not any("ADD VECTOR INDEX" in s for s in statements(cursor))
    assert db.case_config.ddl_buffer_size is None

    original = cursor.execute.side_effect

    def dup_key(sql, params=None):
        if sql.startswith("ALTER TABLE"):
            raise mysql.DatabaseError("Duplicate key name 'v'", errno=1061)
        return original(sql, params)

    cursor.execute.side_effect = dup_key
    with db.init():
        db._create_vector_index()


def test_global_permission_failure_preserves_old_table(make_db):
    with pytest.raises(RuntimeError, match="SYSTEM_VARIABLES_ADMIN"):
        make_db(drop_old=True, disabled=1, deny_global=True)
    assert not any("DROP TABLE" in s for s in statements(make_db.last_cursor))

    with pytest.raises(RuntimeError, match="resize did not apply"):
        make_db(drop_old=True, cache_limit=2 * 1024**2, resize_applies=False)
    assert not any("DROP TABLE" in s for s in statements(make_db.last_cursor))


def test_insert_validation_pooling_and_retry(make_db, monkeypatch):
    db, _, _ = make_db(drop_old=False, insert_workers=2, with_scalar_labels=True)
    created = []

    def new_conn(self):
        conn, cursor = MagicMock(), MagicMock()
        cursor.description = []
        cursor.fetchall.return_value = []
        cursor.nextset.return_value = None
        created.append((conn, cursor))
        return conn, cursor

    monkeypatch.setattr(PolarDBX, "_create_connection", new_conn)
    with db.init():
        count, err = db.insert_embeddings([[1, np.nan, 3]], [1], ["ok"])
        assert count == 0 and isinstance(err, ValueError)
        assert db.insert_embeddings([[1, 2, 3]] * 4, [0, 1, 2, 3], ["a"] * 4) == (4, None)
        after_first = len(created)
        assert after_first <= 3
        assert db.insert_embeddings([[1, 2, 3]] * 4, [4, 5, 6, 7], ["b"] * 4) == (4, None)
        assert len(created) == after_first
    for conn, cursor in created:
        conn.close.assert_called_once()
        cursor.close.assert_called_once()


def test_filter_templates_and_search_embedding(make_db):
    db, _, cursor = make_db(drop_old=False, with_scalar_labels=True)
    cursor.fetchall.return_value = [(10,), (20,)]
    with db.init():
        db.prepare_filter(non_filter)
        assert db.search_embedding([1.0, 2.0, 3.0], k=2) == [10, 20]
        assert "WHERE" not in cursor.execute.call_args.args[0]

        db.prepare_filter(IntFilter(int_value=10))
        assert db.search_embedding([1.0, 2.0, 3.0], k=2) == [10, 20]
        assert "WHERE id >= %s" in cursor.execute.call_args.args[0]

        db.prepare_filter(LabelFilter(label_percentage=0.5))
        assert db.search_embedding([1.0, 2.0, 3.0], k=2) == [10, 20]
        assert "WHERE labels = %s" in cursor.execute.call_args.args[0]


def test_apply_barrier_and_cache_budget_checks(make_db, monkeypatch):
    db, _, cursor = make_db(drop_old=False, cache_limit=64 * 1024**2, wait_timeout=5)
    call = MagicMock(
        side_effect=[
            [{"Apply_result": "OK"}, {"Apply_result": "TIMEOUT"}],
            [{"Apply_result": "OK"}, {"Apply_result": "OK"}],
        ]
    )
    monkeypatch.setattr(db, "_call_proc_rows", call)
    db._wait_index_catchup(100)
    assert call.call_count == 2

    monkeypatch.setattr(db, "_call_proc_rows", lambda *a: [{"Apply_result": "UNAVAILABLE"}])
    with pytest.raises(RuntimeError):
        db._wait_index_catchup(100)

    # Estimated_bytes + other occupancy exceeding 64 MiB raises an error.
    cursor.instance_state.assigned = 40 * 1024**2
    cursor.instance_state.cached = 10 * 1024**2
    rows = [{"Apply_result": "SKIPPED", "Index_name": "v", "Total_nodes": 2000, "Estimated_bytes": 40 * 1024**2}]
    monkeypatch.setattr(db, "_call_proc_rows", lambda *a: rows)
    with db.init(), pytest.raises(RuntimeError, match="Graph cache is insufficient"):
        db._verify_cache_budget()


def test_frontend_load_vs_performance_configs():
    from vectordb_bench.backend.cases import CaseLabel
    from vectordb_bench.frontend.config.dbCaseConfigs import get_case_config_inputs
    from vectordb_bench.frontend.config.styles import COLOR_MAP, DB_TO_ICON
    from vectordb_bench.models import CaseConfigParamType

    load_inputs = {cfg.label: cfg for cfg in get_case_config_inputs(DB.PolarDBX, CaseLabel.Load)}
    perf_inputs = {cfg.label: cfg for cfg in get_case_config_inputs(DB.PolarDBX, CaseLabel.Performance)}
    assert load_inputs[CaseConfigParamType.post_load_index].inputConfig["value"] is False
    assert perf_inputs[CaseConfigParamType.post_load_index].inputConfig["value"] is True
    assert CaseConfigParamType.ef_search not in load_inputs
    assert CaseConfigParamType.ef_search in perf_inputs
    cache_cfg = perf_inputs[CaseConfigParamType.hnsw_cache_size].inputConfig
    assert (cache_cfg["value"] - cache_cfg["min"]) % cache_cfg["step"] == 0
    assert DB.PolarDBX in DB_TO_ICON
    assert DB.PolarDBX.value in COLOR_MAP


def test_has_vector_index_matches_exact_index_name(make_db):
    db, _, cursor = make_db(drop_old=False)
    with db.init():
        for ddl, expected in (
            ("CREATE TABLE t (id BIGINT, v VECTOR(3), VECTOR KEY `v` (`v`))", True),
            ('CREATE TABLE t (id BIGINT, v VECTOR(3), VECTOR INDEX "v" ("v"))', True),
            ("CREATE TABLE t (id BIGINT, v VECTOR(3), VECTOR KEY v (v))", True),
            ("CREATE TABLE t (id BIGINT, v VECTOR(3), VECTOR KEY `v2` (`v`))", False),
            ("CREATE TABLE t (id BIGINT, v VECTOR(3))", False),
        ):
            cursor.fetchone.side_effect = None
            cursor.fetchone.return_value = ("t", ddl)
            assert db._has_vector_index() is expected


def test_copy_for_thread_isolates_connection_and_sets_single_worker(make_db):
    db, _, _ = make_db(drop_old=False, insert_workers=4)
    cloned = db.copy_for_thread()
    assert cloned.case_config.insert_workers == 1
    assert db.case_config.insert_workers == 4
    assert cloned.conn is None and cloned.cursor is None


def test_enterprise_cn_auto_detection_partitions_and_optimize(make_db):
    db, _, cursor = make_db(
        drop_old=True,
        version="5.7.25-TDDL-5.4.21-20260701",
        partitions=4,
        post_load_index=True,
        preload=True,
    )
    assert db._is_cn is True
    init_sql = statements(cursor)
    create_stmt = next(s for s in init_sql if "CREATE TABLE" in s)
    assert "PARTITION BY HASH(id) PARTITIONS 4" in create_stmt
    assert not any("vidx_hnsw_cache_size" in s for s in init_sql)
    assert not any("Vidx_cache_pool_limit_bytes" in s for s in init_sql)

    cursor.execute.reset_mock()
    cursor.fetchall.return_value = [("bench.vec_collection", "analyze", "status", "OK")]
    with db.init():
        db.optimize(data_size=100)
    opt_sql = statements(cursor)
    assert any("SET SESSION vidx_hnsw_ef_search" in s for s in opt_sql)
    assert not any("vidx_hnsw_filtered_ann" in s for s in opt_sql)
    assert any("ADD VECTOR INDEX v(v) DISTANCE=EUCLIDEAN M=16 EF_CONSTRUCTION=200" in s for s in opt_sql)
    assert any("ANALYZE TABLE" in s for s in opt_sql)
    assert not any("dbms_vidx." in s for s in opt_sql)


def test_enterprise_cn_ef_construction_fallback_and_dup_key(make_db):
    db, _, cursor = make_db(drop_old=True, version="5.7.25-TDDL-5.4.21-20260701", post_load_index=True)

    orig_execute = cursor.execute.side_effect

    def execute_without_ef_construction(sql, params=None):
        if "EF_CONSTRUCTION=" in sql:
            raise mysql.DatabaseError(
                "ERR-CODE: [TDDL-4500][ERR_PARSER] syntax error, token IDENTIFIER EF_CONSTRUCTION",
                errno=4500,
            )
        return orig_execute(sql, params)

    cursor.execute.side_effect = execute_without_ef_construction
    cursor.fetchall.return_value = [("bench.vec_collection", "analyze", "status", "OK")]
    with db.init():
        db.optimize(data_size=10)
    alter_stmts = [s for s in statements(cursor) if "ADD VECTOR INDEX" in s]
    assert len(alter_stmts) == 2
    assert alter_stmts[1].endswith("ADD VECTOR INDEX v(v) DISTANCE=EUCLIDEAN M=16")

    # Duplicate key name error from CN (TDDL-4664 wrapped in errno 4700) is treated as already created.
    def execute_dup_key(sql, params=None):
        if "ADD VECTOR INDEX" in sql:
            raise mysql.DatabaseError(
                "ERR-CODE: [TDDL-4700][ERR_SERVER] Caused by: ERR-CODE: [TDDL-4664][ERR_DUPLICATE_KEY] Duplicate key name 'v'",
                errno=4700,
            )
        return orig_execute(sql, params)

    cursor.execute.side_effect = execute_dup_key
    with db.init():
        db._create_vector_index()
