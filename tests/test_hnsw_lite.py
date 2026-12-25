import pickle
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from vectordb_bench.backend.cases import CaseLabel
from vectordb_bench.backend.clients import DB, MetricType
from vectordb_bench.backend.clients.hnsw_lite.cli import HnswLite as HnswLiteCli
from vectordb_bench.backend.clients.hnsw_lite.config import HnswLiteConfig, HnswLiteIndexConfig
from vectordb_bench.backend.filter import ExplicitLabelFilter, IntRangeFilter, NewIntFilter, non_filter
from vectordb_bench.frontend.config.dbCaseConfigs import get_case_config_inputs

DIM = 32


def test_registry_and_param_mapping():
    assert DB.HnswLite.init_cls.__name__ == "HnswLite"
    assert DB.HnswLite.config_cls is HnswLiteConfig
    assert DB.HnswLite.case_config_cls() is HnswLiteIndexConfig

    cfg = HnswLiteIndexConfig(
        metric_type=MetricType.COSINE,
        m=16,
        ef_construction=200,
        ef_search=120,
        quantize_type="sq8",
        rerank=True,
        use_mmap=True,
        threads=2,
    )
    assert cfg.index_param() == {
        "metric": "cosine",
        "m": 16,
        "ef_construction": 200,
        "quantize_type": "sq8",
        "rerank": True,
        "use_mmap": True,
        "threads": 2,
    }
    assert cfg.search_param() == {"ef_search": 120}

    assert len(get_case_config_inputs(DB.HnswLite, CaseLabel.Load)) >= 4
    assert len(get_case_config_inputs(DB.HnswLite, CaseLabel.Performance)) >= 5


def test_cli_help():
    res = CliRunner().invoke(HnswLiteCli, ["--help"])
    assert res.exit_code == 0
    assert "--ef-construction" in res.output
    assert "--quantize-type" in res.output
    assert "--use-mmap" in res.output


def test_insert_optimize_pickle_and_search(tmp_path: Path):
    pytest.importorskip("hnsw_lite_lib")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((400, DIM)).astype(np.float32)
    ids = (np.arange(400) * 2 + 10).tolist()

    cfg = HnswLiteIndexConfig(metric_type=MetricType.L2, m=16, ef_construction=100, ef_search=100, use_mmap=True)
    db = DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=True)

    with db.init():
        n1, err1 = db.insert_embeddings(x[:200].tolist(), ids[:200])
        n2, err2 = db.insert_embeddings(x[200:].tolist(), ids[200:])
        assert err1 is None
        assert n1 == 200
        assert err2 is None
        assert n2 == 200
    with db.init():
        db.optimize(data_size=400)

    # Simulate spawned multiprocessing search worker via pickle round-trip.
    worker = pickle.loads(pickle.dumps(db))  # noqa: S301
    worker.prepare_filter(non_filter)
    with worker.init():
        for q in (0, 150, 399):
            res = worker.search_embedding(x[q].tolist(), k=5)
            assert res[0] == ids[q]
        batch = worker.search_embeddings(x[[0, 150, 399]].tolist(), k=5)
        assert [r[0] for r in batch] == [ids[0], ids[150], ids[399]]


def test_int_label_and_range_filters(tmp_path: Path):
    pytest.importorskip("hnsw_lite_lib")
    rng = np.random.default_rng(11)
    n = 300
    x = rng.standard_normal((n, DIM)).astype(np.float32)
    ids = list(range(n))
    labels = [f"grp_{i % 5}" for i in range(n)]
    int_attr = [i * 10 for i in range(n)]

    cfg = HnswLiteIndexConfig(metric_type=MetricType.COSINE, m=16, ef_construction=100, ef_search=100, use_mmap=True)
    db = DB.HnswLite.init_cls(
        DIM,
        {"path": str(tmp_path)},
        cfg,
        drop_old=True,
        with_scalar_labels=True,
        range_filter_field="int_attr",
    )

    with db.init():
        inserted, err = db.insert_embeddings(
            x.tolist(),
            ids,
            labels_data=labels,
            int_data={"int_attr": int_attr},
        )
        assert err is None
        assert inserted == n
    with db.init():
        db.optimize(data_size=n)

    # NumGE filter (id >= 250)
    db.prepare_filter(NewIntFilter(filter_rate=0.5, int_value=250))
    with db.init():
        res = db.search_embedding(x[260].tolist(), k=10)
        assert res[0] == 260
        assert all(i >= 250 for i in res)

    # StrEqual label filter (label == "grp_3")
    db.prepare_filter(
        ExplicitLabelFilter(label_value="grp_3", selectivity=0.2, gt_file_name="gt.parquet", matching_rows=60)
    )
    with db.init():
        res = db.search_embedding(x[13].tolist(), k=10)
        assert res[0] == 13
        assert all(i % 5 == 3 for i in res)

    # NumRange filter (1000 <= int_attr < 1500 => ids in [100, 150))
    db.prepare_filter(
        IntRangeFilter(int_field="int_attr", low=1000, high_exclusive=1500, gt_file_name="gt.parquet", matching_rows=50)
    )
    with db.init():
        res = db.search_embedding(x[120].tolist(), k=10)
        assert res[0] == 120
        assert all(100 <= i < 150 for i in res)


def test_sq8_quantization(tmp_path: Path):
    pytest.importorskip("hnsw_lite_lib")
    rng = np.random.default_rng(19)
    x = rng.standard_normal((250, DIM)).astype(np.float32)
    ids = list(range(250))
    cfg = HnswLiteIndexConfig(
        metric_type=MetricType.L2,
        m=16,
        ef_construction=100,
        ef_search=100,
        quantize_type="sq8",
        rerank=True,
    )
    db = DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=True)
    with db.init():
        n, err = db.insert_embeddings(x.tolist(), ids)
        assert err is None
        assert n == 250
    with db.init():
        db.optimize(data_size=250)
    with db.init():
        res = db.search_embedding(x[42].tolist(), k=5)
        assert res[0] == 42
