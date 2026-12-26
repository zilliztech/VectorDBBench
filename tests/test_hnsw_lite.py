import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from vectordb_bench.backend.cases import CaseLabel, CaseType
from vectordb_bench.backend.clients import DB, MetricType
from vectordb_bench.backend.clients.hnsw_lite.cli import HnswLite as HnswLiteCli
from vectordb_bench.backend.clients.hnsw_lite.config import HnswLiteConfig, HnswLiteIndexConfig
from vectordb_bench.backend.clients.hnsw_lite.hnsw_lite import INDEX_FILE, MANIFEST_FILE, MMAP_FILE
from vectordb_bench.backend.filter import ExplicitLabelFilter, IntRangeFilter, NewIntFilter, non_filter
from vectordb_bench.frontend.config.dbCaseConfigs import (
    UI_CASE_CLUSTERS,
    UICaseItem,
    UICaseItemCluster,
    get_case_config_inputs,
    get_selectable_case_items,
)
from vectordb_bench.models import CaseConfig, TaskConfig

DIM = 32
DEFAULT_IDENTITY = {"name": "random", "size": 400, "seed": 7}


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

    assert get_case_config_inputs(DB.HnswLite, CaseLabel.Load) == []
    assert len(get_case_config_inputs(DB.HnswLite, CaseLabel.Performance)) >= 5


def test_cli_help():
    res = CliRunner().invoke(HnswLiteCli, ["--help"])
    assert res.exit_code == 0
    assert "--ef-construction" in res.output
    assert "--quantize-type" in res.output
    assert "--use-mmap" in res.output


@pytest.mark.parametrize(
    "case_type",
    [
        CaseType.CapacityDim128,
        CaseType.CapacityDim960,
        CaseType.StreamingPerformanceCase,
        CaseType.StreamingCustomDataset,
    ],
)
def test_unsupported_workloads_rejected_before_client_creation(tmp_path: Path, case_type: CaseType):
    path = tmp_path / "index"
    with pytest.raises(ValidationError, match="streaming and capacity cases are unsupported"):
        TaskConfig(
            db=DB.HnswLite,
            db_config=HnswLiteConfig(db_label="test", path=str(path)),
            db_case_config=HnswLiteIndexConfig(),
            case_config=CaseConfig(case_id=case_type),
            insert_batch_size=1,
        )
    assert not path.exists()

    result = CliRunner().invoke(HnswLiteCli, ["--case-type", case_type.name, "--path", str(path)])
    assert result.exit_code != 0
    assert "streaming and capacity cases are unsupported" in str(result.exception)
    assert not path.exists()


def test_ui_hides_unsupported_workloads_for_hnsw_lite():
    items = [UICaseItem(cases=[], label=label.name, caseLabel=label) for label in CaseLabel]
    cluster = UICaseItemCluster(label="test", uiCaseItems=items)
    for dbs in ([DB.HnswLite], [DB.Milvus, DB.HnswLite]):
        selected = get_selectable_case_items(cluster, dbs)
        assert [item.caseLabel for item in selected] == [CaseLabel.Performance]
        for actual_cluster in UI_CASE_CLUSTERS:
            assert all(
                case.case.label == CaseLabel.Performance
                for item in get_selectable_case_items(actual_cluster, dbs)
                for case in item.cases
            )


def test_manifest_identity_and_corruption_validation(tmp_path: Path):
    cfg = HnswLiteIndexConfig(metric_type=MetricType.COSINE, m=16, ef_construction=200, ef_search=100)

    with pytest.raises(ValueError, match="dataset identity"):
        DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=True)

    # Initial creation writes manifest with built=False.
    db = DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=True, dataset_identity=DEFAULT_IDENTITY)
    assert (db.root / MANIFEST_FILE).is_file()

    # Search-only parameter change (ef_search) is allowed on reuse.
    DB.HnswLite.init_cls(
        DIM,
        {"path": str(tmp_path)},
        cfg.model_copy(update={"ef_search": 250}),
        drop_old=False,
        dataset_identity=DEFAULT_IDENTITY,
    )

    # Build/schema/dataset mismatches must fail closed.
    for change in (
        {"metric_type": MetricType.L2},
        {"m": 32},
        {"ef_construction": 250},
        {"quantize_type": "sq8"},
        {"rerank": False},
        {"use_mmap": False},
        {"threads": 2},
    ):
        with pytest.raises(ValueError, match="dataset or build settings do not match"):
            DB.HnswLite.init_cls(
                DIM,
                {"path": str(tmp_path)},
                cfg.model_copy(update=change),
                drop_old=False,
                dataset_identity=DEFAULT_IDENTITY,
            )

    with pytest.raises(ValueError, match="dataset or build settings do not match"):
        DB.HnswLite.init_cls(
            DIM,
            {"path": str(tmp_path)},
            cfg,
            drop_old=False,
            dataset_identity={"name": "other", "size": 400},
        )

    with pytest.raises(ValueError, match="dataset or build settings do not match"):
        DB.HnswLite.init_cls(
            DIM,
            {"path": str(tmp_path)},
            cfg,
            drop_old=False,
            with_scalar_labels=True,
            dataset_identity=DEFAULT_IDENTITY,
        )

    # Incomplete built state (manifest says built=True but files are missing) must fail closed.
    manifest = json.loads((db.root / MANIFEST_FILE).read_text())
    manifest["built"] = True
    manifest["has_mmap"] = True
    (db.root / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=False, dataset_identity=DEFAULT_IDENTITY)

    # Index present without mmap when has_mmap=True must also fail closed.
    (db.root / INDEX_FILE).write_bytes(b"stub")
    with pytest.raises(ValueError, match="incomplete"):
        DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=False, dataset_identity=DEFAULT_IDENTITY)
    (db.root / MMAP_FILE).write_bytes(b"stub")
    DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=False, dataset_identity=DEFAULT_IDENTITY)

    # Corrupt manifest or non-empty directory without manifest must fail closed.
    (db.root / MANIFEST_FILE).write_text("{not-json")
    with pytest.raises(ValueError, match="unreadable"):
        DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=False, dataset_identity=DEFAULT_IDENTITY)

    (db.root / MANIFEST_FILE).unlink()
    with pytest.raises(ValueError, match="no identity manifest"):
        DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=False, dataset_identity=DEFAULT_IDENTITY)


def test_insert_optimize_pickle_reuse_and_search(tmp_path: Path):
    pytest.importorskip("hnsw_lite_lib")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((400, DIM)).astype(np.float32)
    ids = (np.arange(400) * 2 + 10).tolist()

    cfg = HnswLiteIndexConfig(metric_type=MetricType.L2, m=16, ef_construction=100, ef_search=100, use_mmap=True)
    db = DB.HnswLite.init_cls(DIM, {"path": str(tmp_path)}, cfg, drop_old=True, dataset_identity=DEFAULT_IDENTITY)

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

    # Reuse saved index for an ef_search sweep and confirm inserts into built index are refused.
    sweep = DB.HnswLite.init_cls(
        DIM,
        {"path": str(tmp_path)},
        cfg.model_copy(update={"ef_search": 160}),
        drop_old=False,
        dataset_identity=DEFAULT_IDENTITY,
    )
    with sweep.init():
        assert sweep.search_embedding(x[150].tolist(), k=5)[0] == ids[150]
        sweep.optimize()
        count, err = sweep.insert_embeddings(x[:1].tolist(), [9999])
        assert count == 0
        assert isinstance(err, ValueError)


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
        dataset_identity={"name": "filtered", "size": n},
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
    db = DB.HnswLite.init_cls(
        DIM, {"path": str(tmp_path)}, cfg, drop_old=True, dataset_identity={"name": "sq8", "size": 250}
    )
    with db.init():
        n, err = db.insert_embeddings(x.tolist(), ids)
        assert err is None
        assert n == 250
    with db.init():
        db.optimize(data_size=250)
    with db.init():
        res = db.search_embedding(x[42].tolist(), k=5)
        assert res[0] == 42
