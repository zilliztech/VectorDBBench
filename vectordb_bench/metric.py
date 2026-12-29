import logging
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from itertools import islice
from math import log2

import numpy as np

log = logging.getLogger(__name__)

RECALL_CUTOFFS = (100, 1_000, 10_000, 100_000, 1_000_000)


@dataclass
class Metric:
    """result metrics"""

    # for load cases
    max_load_count: int = 0

    # for both performace and streaming cases
    insert_duration: float = 0.0
    optimize_duration: float = 0.0
    load_duration: float = 0.0  # insert + optimize

    # for performance cases
    qps: float = 0.0
    serial_latency_p99: float = 0.0
    serial_latency_p95: float = 0.0
    serial_latency_p50: float = 0.0
    recall: float = 0.0
    recall_min: float | None = None
    recall_p1: float | None = None
    recall_p5: float | None = None
    recall_p10: float | None = None
    recall_at: dict[int, float] = field(default_factory=dict)
    ndcg: float = 0.0
    mrr: float = 0.0
    conc_num_list: list[int] = field(default_factory=list)
    conc_qps_list: list[float] = field(default_factory=list)
    conc_latency_p99_list: list[float] = field(default_factory=list)
    conc_latency_p95_list: list[float] = field(default_factory=list)
    conc_latency_p50_list: list[float] = field(default_factory=list)
    conc_latency_avg_list: list[float] = field(default_factory=list)
    payload_profile: str = "ids_only"
    payload_estimated_bytes_per_query: int = 0

    inserted_count: int = 0
    insert_rows_per_second: float = 0.0
    insert_completion_seconds: float = 0.0
    searchable_after_insert_seconds: float = 0.0
    indexed_after_searchable_seconds: float = 0.0
    additional_parameters: dict = field(default_factory=dict)

    # for streaming cases
    st_ideal_insert_duration: int = 0
    st_search_stage_list: list[int] = field(default_factory=list)
    st_search_time_list: list[float] = field(default_factory=list)
    st_max_qps_list_list: list[float] = field(default_factory=list)
    st_recall_list: list[float] = field(default_factory=list)
    st_recall_min_list: list[float | None] = field(default_factory=list)
    st_recall_p1_list: list[float | None] = field(default_factory=list)
    st_recall_p5_list: list[float | None] = field(default_factory=list)
    st_recall_p10_list: list[float | None] = field(default_factory=list)
    st_ndcg_list: list[float] = field(default_factory=list)
    st_serial_latency_p99_list: list[float] = field(default_factory=list)
    st_serial_latency_p95_list: list[float] = field(default_factory=list)
    st_conc_failed_rate_list: list[float] = field(default_factory=list)

    # for streaming cases - concurrent latency data per stage
    st_conc_num_list_list: list[list[int]] = field(default_factory=list)
    st_conc_qps_list_list: list[list[float]] = field(default_factory=list)
    st_conc_latency_p99_list_list: list[list[float]] = field(default_factory=list)
    st_conc_latency_p95_list_list: list[list[float]] = field(default_factory=list)
    st_conc_latency_avg_list_list: list[list[float]] = field(default_factory=list)


QURIES_PER_DOLLAR_METRIC = "QP$ (Quries per Dollar)"
LOAD_DURATION_METRIC = "load_duration"
SERIAL_LATENCY_P99_METRIC = "serial_latency_p99"
SERIAL_LATENCY_P95_METRIC = "serial_latency_p95"
SERIAL_LATENCY_P50_METRIC = "serial_latency_p50"
MAX_LOAD_COUNT_METRIC = "max_load_count"
QPS_METRIC = "qps"
RECALL_METRIC = "recall"

metric_unit_map = {
    LOAD_DURATION_METRIC: "s",
    SERIAL_LATENCY_P99_METRIC: "ms",
    SERIAL_LATENCY_P95_METRIC: "ms",
    SERIAL_LATENCY_P50_METRIC: "ms",
    MAX_LOAD_COUNT_METRIC: "K",
    QURIES_PER_DOLLAR_METRIC: "K",
}

lower_is_better_metrics = [
    LOAD_DURATION_METRIC,
    SERIAL_LATENCY_P99_METRIC,
    SERIAL_LATENCY_P95_METRIC,
    SERIAL_LATENCY_P50_METRIC,
]

metric_order = [
    QPS_METRIC,
    RECALL_METRIC,
    LOAD_DURATION_METRIC,
    SERIAL_LATENCY_P99_METRIC,
    SERIAL_LATENCY_P95_METRIC,
    SERIAL_LATENCY_P50_METRIC,
    MAX_LOAD_COUNT_METRIC,
]


def isLowerIsBetterMetric(metric: str) -> bool:
    return metric in lower_is_better_metrics


def calc_recall(count: int, ground_truth: Iterable[int], got: Iterable[int]) -> float:
    if count <= 0:
        return 0.0

    ground_truth_ids = set(ground_truth)
    hits = {result for result in islice(got, count) if result in ground_truth_ids}
    return len(hits) / count


@cache
def get_ideal_dcg(k: int):
    if k <= 0:
        return 0.0

    ranks = np.arange(2, k + 2, dtype=np.float64)
    return float(np.sum(1 / np.log2(ranks)))


def _build_ground_truth_ranks(ground_truth: Iterable[int]) -> dict[int, int]:
    ranks = {}
    for rank, neighbor_id in enumerate(ground_truth):
        ranks.setdefault(neighbor_id, rank)
    return ranks


def _calc_ndcg_from_ranks(ground_truth_ranks: dict[int, int], got: Iterable[int], ideal_dcg: float) -> float:
    if ideal_dcg <= 0:
        return 0.0

    dcg = 0.0
    for got_id in set(got):
        rank = ground_truth_ranks.get(got_id)
        if rank is not None:
            dcg += 1 / np.log2(rank + 2)
    return dcg / ideal_dcg


def calc_ndcg(ground_truth: Iterable[int], got: Iterable[int], ideal_dcg: float) -> float:
    return _calc_ndcg_from_ranks(_build_ground_truth_ranks(ground_truth), got, ideal_dcg)


def calc_vector_metrics(
    count: int,
    ground_truth: Iterable[int],
    got: Iterable[int],
    recall_cutoffs: Iterable[int] = RECALL_CUTOFFS,
) -> tuple[float, float, dict[int, float]]:
    if count <= 0:
        return 0.0, 0.0, {}

    ground_truth_ranks = _build_ground_truth_ranks(islice(ground_truth, count))
    recall_at = dict.fromkeys((k for k in recall_cutoffs if 0 < k <= count), 0.0)
    cutoffs = sorted(recall_at)
    # The last bucket holds hits beyond every requested prefix.
    first_hits = [0] * (len(cutoffs) + 1)
    hits = 0
    dcg = 0.0
    for position, result in enumerate(islice(got, count)):
        # Only the first occurrence can contribute, even at larger cutoffs.
        rank = ground_truth_ranks.pop(result, None)
        if rank is None:
            continue
        hits += 1
        dcg += 1 / log2(rank + 2)
        # A hit counts at every cutoff larger than both zero-based ranks.
        first_hits[bisect_right(cutoffs, max(position, rank))] += 1

    prefix_hits = 0
    for i, k in enumerate(cutoffs):
        prefix_hits += first_hits[i]
        recall_at[k] = prefix_hits / k

    return hits / count, dcg / get_ideal_dcg(count), recall_at


def _positive_fts_qrels(ground_truth: dict[str, int] | list[int] | list[str]) -> dict[str, int]:
    if isinstance(ground_truth, dict):
        return {str(doc_id): int(rel) for doc_id, rel in ground_truth.items() if int(rel) > 0}
    return {str(doc_id): 1 for doc_id in ground_truth}


def calc_recall_fts(k: int, ground_truth: dict[str, int] | list[int] | list[str], got: list[int] | list[str]) -> float:
    gt = _positive_fts_qrels(ground_truth)
    if not gt or k <= 0:
        return 0.0
    got_set = {str(doc_id) for doc_id in got[:k]}
    return len(set(gt) & got_set) / len(gt)


def calc_mrr_fts(k: int, ground_truth: dict[str, int] | list[int] | list[str], got: list[int] | list[str]) -> float:
    gt = _positive_fts_qrels(ground_truth)
    if not gt or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(got[:k], start=1):
        if str(doc_id) in gt:
            return 1 / rank
    return 0.0


def calc_ndcg_fts(k: int, ground_truth: dict[str, int] | list[int] | list[str], got: list[int] | list[str]) -> float:
    return calc_fts_metrics(k, ground_truth, got)[1]


def calc_fts_metrics(
    k: int,
    ground_truth: dict[str, int] | list[int] | list[str],
    got: Iterable[int | str],
) -> tuple[float, float, float]:
    """Return recall, nDCG and MRR from a single pass over ranked results."""
    gt = _positive_fts_qrels(ground_truth)
    if not gt or k <= 0:
        return 0.0, 0.0, 0.0

    relevant = len(gt)
    ideal_dcg = sum(rel / log2(rank + 1) for rank, rel in enumerate(sorted(gt.values(), reverse=True)[:k], start=1))
    dcg = 0.0
    mrr = 0.0
    for rank, raw_doc_id in enumerate(islice(got, k), start=1):
        # gt is a private copy. Consuming a hit prevents double counting
        # while duplicates still take their original positions in the ranking.
        rel = gt.pop(str(raw_doc_id), None)
        if rel is None:
            continue
        if not mrr:
            mrr = 1 / rank
        dcg += rel / log2(rank + 1)

    return (relevant - len(gt)) / relevant, dcg / ideal_dcg, mrr
