from dataclasses import asdict

from pydantic import BaseModel

from vectordb_bench.backend.cases import CaseLabel
from vectordb_bench.models import TestResult


class FormatResult(BaseModel):
    # db_config
    task_label: str = ""
    timestamp: int = 0
    db: str = ""
    db_label: str = ""  # perf-x86
    version: str = ""
    note: str = ""

    # params
    params: dict = {}

    # case_config
    case_name: str = ""
    dataset: str = ""
    dim: int = 0
    filter_type: str = ""  # FilterType(Enum).value
    filter_rate: float = 0
    k: int = 100

    # metrics
    max_load_count: int = 0
    load_duration: float = 0
    qps: float = 0
    serial_latency_p99: float = 0
    serial_latency_p95: float = 0
    serial_latency_p50: float = 0
    recall: float = 0
    recall_min: float | None = None
    recall_p1: float | None = None
    recall_p5: float | None = None
    recall_p10: float | None = None
    st_ideal_insert_duration: int = 0
    st_search_stage_list: list[int] = []
    st_search_time_list: list[float] = []
    st_max_qps_list_list: list[float] = []
    st_recall_list: list[float] = []
    st_recall_min_list: list[float | None] = []
    st_recall_p1_list: list[float | None] = []
    st_recall_p5_list: list[float | None] = []
    st_recall_p10_list: list[float | None] = []
    st_ndcg_list: list[float] = []
    st_serial_latency_p99_list: list[float] = []
    st_serial_latency_p95_list: list[float] = []
    st_conc_failed_rate_list: list[float] = []
    st_conc_num_list_list: list[list[int]] = []
    st_conc_qps_list_list: list[list[float]] = []
    st_conc_latency_p99_list_list: list[list[float]] = []
    st_conc_latency_p95_list_list: list[list[float]] = []
    st_conc_latency_avg_list_list: list[list[float]] = []
    recall_at: dict[int, float] = {}
    ndcg: float = 0
    mrr: float = 0
    payload_profile: str = "ids_only"
    payload_estimated_bytes_per_query: int = 0
    dataset_metadata: dict | None = None
    conc_num_list: list[int] = []
    conc_qps_list: list[float] = []
    conc_latency_p99_list: list[float] = []
    conc_latency_p95_list: list[float] = []
    conc_latency_p50_list: list[float] = []
    conc_latency_avg_list: list[float] = []


def format_results(test_results: list[TestResult], task_label: str) -> list[dict]:
    results = []
    for test_result in test_results:
        if test_result.task_label == task_label:
            for case_result in test_result.results:
                task_config = case_result.task_config
                case_config = task_config.case_config
                case = case_config.case
                if case.label == CaseLabel.Load:
                    continue
                dataset = case.dataset.data
                filter_ = case.filters
                metrics = asdict(case_result.metrics)
                for k, v in metrics.items():
                    if isinstance(v, list) and len(v) > 0:
                        metrics[k] = [round(d, 6) if isinstance(d, float) else d for d in v]
                results.append(
                    FormatResult(
                        task_label=test_result.task_label,
                        timestamp=int(test_result.timestamp),
                        db=task_config.db.value,
                        db_label=task_config.db_config.db_label,
                        version=task_config.db_config.version,
                        note=task_config.db_config.note,
                        params=task_config.db_case_config.model_dump(),
                        case_name=case.name,
                        dataset=dataset.full_name,
                        dim=getattr(dataset, "dim", 0),
                        filter_type=filter_.type.name,
                        filter_rate=filter_.filter_rate,
                        k=task_config.case_config.k,
                        dataset_metadata=(
                            case_result.dataset_metadata.model_dump(mode="json")
                            if case_result.dataset_metadata is not None
                            else None
                        ),
                        **metrics,
                    ).model_dump()
                )
    return results
