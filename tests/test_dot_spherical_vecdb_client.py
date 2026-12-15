"""Unit tests for the DOT Spherical VecDB v2.3.1 VectorDBBench client."""

from __future__ import annotations

import concurrent.futures
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType
from vectordb_bench.backend.clients.dot_spherical_vecdb import (
    DotSphericalConfig,
    DotSphericalE8Config,
    DotSphericalHNSWConfig,
    DotSphericalIndexConfig,
    DotSphericalIVFConfig,
    DotSphericalVecDB,
)
from vectordb_bench.backend.clients.dot_spherical_vecdb import cli as dot_cli
from vectordb_bench.metric import Metric
from vectordb_bench.models import CaseConfig, CaseResult, CaseType, TaskConfig, TestResult


def _make_cone(n: int, dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)
    x = 0.5 * pole[None, :] + 0.866 * (rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


def test_registry_and_configs() -> None:
    assert DB.DotSphericalVecDB.init_cls is DotSphericalVecDB
    assert DB.DotSphericalVecDB.config_cls is DotSphericalConfig
    assert DB.DotSphericalVecDB.case_config_cls(IndexType.HNSW) is DotSphericalHNSWConfig
    assert DB.DotSphericalVecDB.case_config_cls(IndexType.IVF_RABITQ) is DotSphericalIVFConfig
    assert DB.DotSphericalVecDB.case_config_cls(None) is DotSphericalE8Config

    db_cfg = DotSphericalConfig()
    assert "dot_spherical_vdbb_store_" in db_cfg.db_path

    cfg = DotSphericalIndexConfig(metric_type=MetricType.COSINE, mode="hnsw")
    assert cfg.index_param()["metric_type"] == "COSINE"

    with pytest.raises(ValueError, match="COSINE and IP/MIPS"):
        DotSphericalIndexConfig(metric_type=MetricType.L2, mode="hnsw").index_param()

    with pytest.raises(ValueError, match="M >= 4"):
        DotSphericalIndexConfig(mode="hnsw", M=2).index_param()

    with pytest.raises(ValueError, match="nprobe >= 1"):
        DotSphericalIndexConfig(mode="ivf", nprobe=0).search_param()

    client = DotSphericalVecDB(dim=128, db_config=db_cfg, db_case_config=cfg)
    unpickled = pickle.loads(pickle.dumps(client))  # noqa: S301
    assert unpickled.dim == 128
    assert unpickled.use_mmap is True
    assert unpickled._id_chunks == []


def test_cli_forwards_db_label_and_index_type(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    def fake_run(**kwargs):
        captured.append(kwargs)

    monkeypatch.setattr(dot_cli, "run", fake_run)
    runner = CliRunner()

    res_hnsw = runner.invoke(
        dot_cli.DotSphericalVecDB,
        ["--mode", "hnsw", "--m", "24", "--e8-residual", "--db-label", "hnsw_e8_label", "--dry-run"],
    )
    assert res_hnsw.exit_code == 0, res_hnsw.output
    assert captured[-1]["db_config"].db_label == "hnsw_e8_label"
    assert captured[-1]["db_case_config"].index is IndexType.HNSW_SQ
    assert captured[-1]["db_case_config"].M == 24

    res_ivf = runner.invoke(
        dot_cli.DotSphericalVecDB,
        ["--mode", "ivf", "--no-e8-residual", "--db-label", "ivf_4b_label", "--dry-run"],
    )
    assert res_ivf.exit_code == 0, res_ivf.output
    assert captured[-1]["db_config"].db_label == "ivf_4b_label"
    assert captured[-1]["db_case_config"].index is IndexType.IVF_RABITQ
    assert captured[-1]["db_case_config"].rerank_k == 0


def test_result_json_roundtrip(tmp_path: Path) -> None:
    task = TaskConfig(
        db=DB.DotSphericalVecDB,
        db_config=DotSphericalConfig(db_label="hnsw_paley4", db_path=str(tmp_path)),
        db_case_config=DotSphericalE8Config(metric_type=MetricType.COSINE),
        case_config=CaseConfig(case_id=CaseType.Performance1536D50K),
    )
    tr = TestResult(run_id="r1", task_label="t1", results=[CaseResult(metrics=Metric(), task_config=task)])
    tr.write_db_file(tmp_path, tr, "dotsphericalvecdb")
    written = next(tmp_path.glob("result_*.json"))
    reloaded = TestResult.read_file(written)
    assert reloaded.results[0].task_config.db is DB.DotSphericalVecDB
    assert reloaded.results[0].task_config.db_config.db_label == "hnsw_paley4"
    assert reloaded.results[0].task_config.db_case_config.e8_residual is True


def test_insert_optimize_and_multiprocess_reload() -> None:
    pytest.importorskip("spherical_index")
    vectors = _make_cone(240, 384, seed=2026)
    ids = [1_000_000_000_000 + i for i in range(240)]

    with tempfile.TemporaryDirectory() as td:
        db_cfg = DotSphericalConfig(db_path=str(Path(td)), num_threads=2)
        for case_cfg in (
            DotSphericalHNSWConfig(M=12, ef_construction=64, ef_search=48),
            DotSphericalE8Config(M=12, ef_construction=64, ef_search=48, rerank_k=32),
            DotSphericalIVFConfig(nlist=12, nprobe=6, rerank_k=32),
        ):
            client = DotSphericalVecDB(
                dim=384,
                db_config=db_cfg,
                db_case_config=case_cfg,
                collection_name=f"c_{case_cfg.mode}_{int(case_cfg.e8_residual)}",
                drop_old=True,
            )
            with client.init():
                # 4-thread concurrent insert (mimics ConcurrentInsertRunner)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futs = [
                        pool.submit(
                            client.insert_embeddings,
                            vectors[i : i + 60],
                            metadata=ids[i : i + 60],
                        )
                        for i in range(0, 240, 60)
                    ]
                    for f in futs:
                        n_ins, err = f.result()
                        assert err is None
                        assert n_ins == 60
                client.optimize(240)

            # Simulate MultiProcessingSearchRunner `spawn` pickle reload (`mmap=True`)
            spawned = pickle.loads(pickle.dumps(client))  # noqa: S301
            with spawned.init():
                assert spawned._index.is_readonly is True
                # 4-thread concurrent search on shared instance (verifies thread-local _prep_buf)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    q_ids = [20, 77, 135, 210]
                    res = list(pool.map(lambda qi, s=spawned: s.search_embedding(vectors[qi], k=10)[0], q_ids))
                    assert res == [1_000_000_000_000 + qi for qi in q_ids]
                res100 = spawned.search_embedding(vectors[77].tolist(), k=100)
                res_b = spawned.search_embeddings(vectors[76:79].tolist(), k=10)
                assert spawned.search_embeddings([], k=10) == []
                assert res100[0] == 1_000_000_000_077
                assert [r[0] for r in res_b] == [
                    1_000_000_000_076,
                    1_000_000_000_077,
                    1_000_000_000_078,
                ]

            # Guard: mismatched persisted dimension raises ValueError on reload
            wrong_dim = DotSphericalVecDB(
                dim=128,
                db_config=db_cfg,
                db_case_config=case_cfg,
                collection_name=f"c_{case_cfg.mode}_{int(case_cfg.e8_residual)}",
                drop_old=False,
            )
            with pytest.raises(ValueError, match="expected dim=128"), wrong_dim.init():
                pass

            # Simulate SerialInsertRunner.run_endlessness reopening persisted mmap index and appending
            with spawned.init():
                n_more, err_more = spawned.insert_embeddings(
                    vectors[:16], metadata=[2_000_000_000_000 + i for i in range(16)]
                )
                assert err_more is None
                assert n_more == 16
                assert spawned._index.ntotal == 256

            # Guard: drop_old=True only removes DOT Spherical VecDB files, never unrelated user files
            sentinel = client.db_path / "unrelated_user_file.txt"
            sentinel.write_text("keep", encoding="utf-8")
            DotSphericalVecDB(
                dim=384,
                db_config=db_cfg,
                db_case_config=case_cfg,
                collection_name=f"c_{case_cfg.mode}_{int(case_cfg.e8_residual)}",
                drop_old=True,
            )
            assert sentinel.exists()
            assert sentinel.read_text(encoding="utf-8") == "keep"
            assert not (client.db_path / "manifest.json").exists()


def test_nan_insert_is_atomic() -> None:
    pytest.importorskip("spherical_index")
    vectors = _make_cone(64, 128, seed=9)
    bad = vectors[:4].copy()
    bad[1, 3] = np.nan
    with tempfile.TemporaryDirectory() as td:
        client = DotSphericalVecDB(
            dim=128,
            db_config=DotSphericalConfig(db_path=td, num_threads=2),
            db_case_config=DotSphericalHNSWConfig(M=12, ef_construction=48, ef_search=32),
            collection_name="nan_guard",
            drop_old=True,
        )
        with client.init():
            n1, e1 = client.insert_embeddings(vectors, metadata=list(range(64)))
            assert e1 is None
            assert n1 == 64
            n2, e2 = client.insert_embeddings(bad, metadata=list(range(100, 104)))
            assert n2 == 0
            assert e2 is not None
            assert client._index.ntotal == 64
