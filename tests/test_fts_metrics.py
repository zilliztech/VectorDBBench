from types import TracebackType
from typing import Any

import pytest

from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.backend.runner.serial_runner import SerialSearchRunner
from vectordb_bench.backend.workload import WorkloadKind
from vectordb_bench.metric import calc_fts_metrics, calc_mrr_fts, calc_ndcg_fts, calc_recall_fts


class FakeSearchDB:
    name = "FakeSearchDB"

    def init(self):
        return self

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return False

    def prepare_filter(self, filters: Any) -> None:
        return None

    def supports_document_payload_profile(self, payload_profile: PayloadProfile) -> bool:
        return payload_profile == PayloadProfile.IDS_ONLY

    def supports_payload_profile(self, payload_profile: PayloadProfile) -> bool:
        return True

    def search_documents(self, query: str, k: int) -> list[str]:
        assert query == "query"
        assert k == 3
        return ["missing", "d2", "d1"]


def test_semantic_fts_metrics_use_relevance_grades():
    qrels = {"d1": 3, "d2": 1}
    got = ["missing", "d2", "d1"]

    assert calc_recall_fts(2, qrels, got) == 0.5
    assert calc_recall_fts(3, qrels, got) == 1.0
    assert calc_mrr_fts(3, qrels, got) == 0.5
    assert calc_ndcg_fts(3, qrels, got) == pytest.approx(0.5869, abs=1e-4)


def test_serial_runner_normalizes_fts_judgments_once():
    class CountingQrels(dict):
        passes = 0

        def items(self):
            self.passes += 1
            return super().items()

    qrels = CountingQrels({"d1": 3, "d2": 1})
    runner = SerialSearchRunner(
        db=FakeSearchDB(),
        test_data=["query"],
        ground_truth=[qrels],
        k=3,
        workload_kind=WorkloadKind.FULL_TEXT,
    )
    runner.search((runner.test_data, runner.ground_truth))
    assert qrels.passes == 1


def test_fts_metrics_count_a_document_once_without_compressing_ranks():
    qrels = {"1": 3, "2": 1, "3": 0}
    results = iter(["3", 1, "1", 2, "next"])
    recall, ndcg, mrr = calc_fts_metrics(4, qrels, results)

    assert recall == 1.0
    assert ndcg == pytest.approx(0.639909, abs=1e-4)
    assert mrr == 0.5
    assert next(results) == "next"
    assert qrels == {"1": 3, "2": 1, "3": 0}
    assert calc_fts_metrics(1, ["1", "2"], [2]) == (0.5, 1.0, 1.0)
    assert calc_fts_metrics(3, {"1": 0}, [1]) == (0.0, 0.0, 0.0)


def test_serial_runner_returns_semantic_fts_metrics():
    runner = SerialSearchRunner(
        db=FakeSearchDB(),
        test_data=["query"],
        ground_truth=[{"d1": 3, "d2": 1}],
        k=3,
        workload_kind=WorkloadKind.FULL_TEXT,
    )

    recall, ndcg, mrr, p99, p95, recall_stats = runner.search((runner.test_data, runner.ground_truth))

    assert recall == 1.0
    assert ndcg == 0.5869
    assert mrr == 0.5
    assert p99 >= 0
    assert p95 >= 0
    assert recall_stats == {"recall_min": 1.0, "recall_p1": 1.0, "recall_p5": 1.0, "recall_p10": 1.0}
