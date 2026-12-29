"""Isolated DN integration tests; set POLARDBX_TEST_SOCKET and select the integration marker."""

import os
import secrets
import uuid

import mysql.connector as mysql
import numpy as np
import pytest

from vectordb_bench.backend.clients.polardbx.config import PolarDBXConfig, PolarDBXHNSWConfig
from vectordb_bench.backend.clients.polardbx.polardbx import PolarDBX
from vectordb_bench.backend.filter import IntFilter, LabelFilter

pytestmark = pytest.mark.integration


@pytest.fixture(params=[False, True], ids=["cext", "pure"])
def server(monkeypatch, request):
    socket = os.environ.get("POLARDBX_TEST_SOCKET")
    if not socket:
        pytest.skip("Set POLARDBX_TEST_SOCKET to an isolated test DN")
    connect = mysql.connect

    def configured_connect(**kw):
        kw["use_pure"] = request.param
        return connect(**kw)

    monkeypatch.setattr(mysql, "connect", configured_connect)
    cfg = PolarDBXConfig(
        user_name=os.environ.get("POLARDBX_TEST_USER", "root"),
        password=os.environ.get("POLARDBX_TEST_PASSWORD", ""),
        unix_socket=socket,
        database="vdbb_it_" + uuid.uuid4().hex[:16],
    )
    conn = mysql.connect(
        user=cfg.user_name, password=cfg.password.get_secret_value(), unix_socket=socket, buffered=True
    )
    conn.autocommit = True
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE `{cfg.database}`")
    cursor.execute(f"CREATE TABLE `{cfg.database}`.sentinel (id INT PRIMARY KEY)")
    cursor.execute(f"INSERT INTO `{cfg.database}`.sentinel VALUES (42)")
    try:
        yield cfg, cursor
    finally:
        cursor.execute(f"DROP DATABASE `{cfg.database}`")
        cursor.close()
        conn.close()


def make_adapter(cfg, with_scalar_labels=False, **kw):
    options = dict(
        metric_type="L2",
        M=6,
        ef_construction=40,
        ef_search=256,
        ddl_threads=4,
        ddl_buffer_size=16777216,
        wait_timeout=10,
    )
    options.update(kw)
    return PolarDBX(
        dim=32,
        db_config=cfg.to_dict(),
        db_case_config=PolarDBXHNSWConfig(**options),
        drop_old=True,
        with_scalar_labels=with_scalar_labels,
    )


def vectors_and_labels(rows=128):
    rng = np.random.default_rng(123)
    vectors = rng.normal(size=(rows, 32)).astype("<f4")
    labels = ["label_50p" if i % 2 == 0 else "other" for i in range(len(vectors))]
    return vectors, labels


def scalar(cursor, sql, args=None):
    cursor.execute(sql, args)
    return cursor.fetchone()[0]


def test_fixed_cache_and_default_ddl_buffer(server):
    cfg, cursor = server
    db = make_adapter(cfg, ddl_buffer_size=None)
    assert scalar(cursor, "SELECT @@GLOBAL.vidx_disabled") == 0
    assert scalar(cursor, "SELECT @@GLOBAL.vidx_hnsw_cache_size") >= db.case_config.hnsw_cache_size
    assert db.case_config.ddl_buffer_size is None
    vectors, _ = vectors_and_labels()
    with db.init():
        assert db.insert_embeddings(vectors.tolist(), list(range(128))) == (128, None)
        db.optimize(128)
        assert scalar(db.cursor, "SELECT @@SESSION.vidx_hnsw_ddl_buffer_size") == scalar(
            cursor, "SELECT @@GLOBAL.vidx_hnsw_cache_size"
        )
        assert scalar(db.cursor, "SELECT @@SESSION.vidx_hnsw_filtered_ann") == 1


@pytest.mark.parametrize("metric", ["L2", "COSINE", "IP"])
def test_metrics_bulk_search_and_filters(server, metric):
    cfg, cursor = server
    db = make_adapter(cfg, with_scalar_labels=True, metric_type=metric, insert_workers=2)
    vectors, labels = vectors_and_labels()
    assert scalar(cursor, f"SELECT id FROM `{cfg.database}`.sentinel") == 42
    with db.init():
        before_mode = scalar(db.cursor, "SELECT @@sql_mode")
        assert "STRICT_TRANS_TABLES" in before_mode
        assert db.insert_embeddings(vectors.tolist(), list(range(128)), labels) == (128, None)
        db.optimize(128)
        assert scalar(db.cursor, "SELECT @@sql_mode") == before_mode
        assert scalar(db.cursor, f"SELECT HEX(v) FROM {db.table_sql} WHERE id=0") == vectors[0].tobytes().hex().upper()
        assert scalar(db.cursor, f"SELECT COUNT(*) FROM {db.table_sql}") == 128

        db.cursor.execute("EXPLAIN " + db.select_sql, (vectors[0].tobytes(), 10))
        names = [column[0] for column in db.cursor.description]
        plan = [dict(zip(names, row, strict=True)) for row in db.cursor.fetchall()]
        assert plan[0]["key"] == "v", plan

        for query in np.random.default_rng(456).normal(size=(5, 32)).astype("<f4"):
            ann = db.search_embedding(query.tolist(), 10)
            db.cursor.execute(
                f"SELECT id FROM {db.table_sql} IGNORE INDEX(v) "
                f"ORDER BY vec_distance_{db.case_config.parse_metric()}(v, _binary %s) LIMIT 10",
                (query.tobytes(),),
            )
            exact = {row[0] for row in db.cursor.fetchall()}
            assert len(ann) == 10 and len(set(ann) & exact) >= 9

        db.prepare_filter(IntFilter(int_value=64))
        found = db.search_embedding(vectors[0].tolist(), 10)
        assert len(found) == 10 and all(i >= 64 for i in found)
        db.prepare_filter(LabelFilter(label_percentage=0.5))
        found = db.search_embedding(vectors[0].tolist(), 10)
        assert len(found) == 10 and all(i % 2 == 0 for i in found)
        assert scalar(cursor, f"SELECT id FROM `{cfg.database}`.sentinel") == 42


def test_inline_index_partial_commit_retry_and_replacement(server, monkeypatch):
    cfg, cursor = server
    db = make_adapter(cfg, with_scalar_labels=True, post_load_index=False, insert_workers=2)
    vectors, labels = vectors_and_labels()
    original = db._insert_batch
    failed = False

    def fail_one_shard(rows):
        nonlocal failed
        if rows[0][0] >= 64 and not failed:
            failed = True
            raise mysql.DatabaseError("injected one-shard failure")
        original(rows)

    monkeypatch.setattr(db, "_insert_batch", fail_one_shard)
    with db.init():
        count, error = db.insert_embeddings(vectors.tolist(), list(range(128)), labels)
        assert count == 0 and error is not None
        assert scalar(cursor, f"SELECT COUNT(*) FROM {db.table_sql}") == 64
        assert db.insert_embeddings(vectors.tolist(), list(range(128)), labels) == (128, None)
        db.optimize(128)
        assert scalar(cursor, f"SELECT COUNT(*) FROM {db.table_sql}") == 128
        changed = (vectors[:2] + 0.25).astype("<f4")
        assert db.insert_embeddings(changed.tolist(), [0, 1], ["new", "new"]) == (2, None)
        db._wait_index_catchup(128)
        assert scalar(cursor, f"SELECT COUNT(*) FROM {db.table_sql}") == 128
        assert scalar(cursor, f"SELECT HEX(v) FROM {db.table_sql} WHERE id=0") == changed[0].tobytes().hex().upper()
        assert scalar(cursor, f"SELECT labels FROM {db.table_sql} WHERE id=0") == "new"


def test_preload_and_barrier_need_only_select(server):
    cfg, cursor = server
    db = make_adapter(cfg, preload=True)
    vectors, _ = vectors_and_labels()
    with db.init():
        assert db.insert_embeddings(vectors.tolist(), list(range(128))) == (128, None)
        db.optimize(128)
    user = "vdbb_reader_" + uuid.uuid4().hex[:8]
    password = secrets.token_hex(16)
    cursor.execute(f"CREATE USER '{user}'@'localhost' IDENTIFIED BY %s", (password,))
    try:
        cursor.execute(f"GRANT SELECT ON `{cfg.database}`.* TO '{user}'@'localhost'")
        reader_cfg = cfg.model_copy(update={"user_name": user})
        reader_cfg.password = type(cfg.password)(password)
        reader = PolarDBX(dim=32, db_config=reader_cfg.to_dict(), db_case_config=db.case_config, drop_old=False)
        with reader.init():
            reader._wait_index_catchup(128)
            rows = reader._call_proc_rows(
                "CALL dbms_vidx.preload(%s, %s, %s, %s)", (cfg.database, db.table_name, "v", 10)
            )
            assert rows and all(row["Apply_result"] == "OK" for row in rows)
            assert all(row["Total_nodes"] == 128 for row in rows)
    finally:
        cursor.execute(f"DROP USER '{user}'@'localhost'")


def test_filter_ann_plan_and_execution(server):
    cfg, _ = server
    db = make_adapter(cfg, with_scalar_labels=True, ef_search=64, M=16, ef_construction=100, insert_workers=2)
    vectors, labels = vectors_and_labels(2000)
    with db.init():
        assert db.insert_embeddings(vectors.tolist(), list(range(2000)), labels) == (2000, None)
        db.optimize(2000)
        query = vectors[0].tobytes()
        cases = [
            (IntFilter(int_value=1000), db.select_sql_int_filter, (1000, query, 10)),
            (LabelFilter(label_percentage=0.5), db.select_sql_label_filter, ("label_50p", query, 10)),
        ]
        for filters, sql, params in cases:
            db.prepare_filter(filters)
            db.cursor.execute("EXPLAIN " + sql, params)
            names = [column[0] for column in db.cursor.description]
            plan = [dict(zip(names, row, strict=True)) for row in db.cursor.fetchall()]
            assert plan[0]["key"] == "v" and "Using vector index" in plan[0]["Extra"], plan
            before = db._cache_stat("Vidx_filtered_query_count")
            result = db.search_embedding(vectors[0].tolist(), 10)
            after = db._cache_stat("Vidx_filtered_query_count")
            assert len(result) == 10 and after > before
            if isinstance(filters, IntFilter):
                assert all(i >= 1000 for i in result)
            else:
                assert all(i % 2 == 0 for i in result)
