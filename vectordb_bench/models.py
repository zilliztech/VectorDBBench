import logging
import pathlib
from dataclasses import asdict
from datetime import date, datetime
from enum import Enum, StrEnum
from typing import Any, ClassVar, Literal, Self

import ujson
from pydantic import ConfigDict, PositiveInt, field_validator, model_validator

from vectordb_bench.backend.dataset import DatasetWithSizeMap

from . import config
from .backend.cases import Case, CaseType, PerformanceCase, type2case
from .backend.clients import (
    DB,
    DBCaseConfig,
    DBConfig,
    EmptyDBCaseConfig,
)
from .backend.clients.api import IndexType, MetricType
from .backend.data_source import DatasetSource
from .backend.payload import PayloadProfile
from .base import BaseModel
from .metric import Metric

log = logging.getLogger(__name__)


class LoadTimeoutError(TimeoutError):
    def __init__(self, duration: int):
        super().__init__(f"capacity case load timeout in {duration}s")


class PerformanceTimeoutError(TimeoutError):
    def __init__(self):
        super().__init__("Performance case optimize timeout")


class ConcurrencySlotTimeoutError(TimeoutError):
    def __init__(self):
        super().__init__("Timeout while waiting for a concurrency slot to become available")


class CaseConfigParamType(Enum):
    """
    Value will be the key of CaseConfig.params and displayed in UI
    """

    IndexType = "IndexType"
    drop_ratio_search = "drop_ratio_search"
    drop_ratio_build = "drop_ratio_build"
    bm25_k1 = "bm25_k1"
    bm25_b = "bm25_b"
    inverted_index_algo = "inverted_index_algo"
    analyzer_tokenizer = "analyzer_tokenizer"
    analyzer_enable_lowercase = "analyzer_enable_lowercase"
    analyzer_max_len = "analyzer_max_len"
    analyzer_max_token_length = "analyzer_max_token_length"  # noqa: S105
    analyzer_stop_words = "analyzer_stop_words"
    index = "index"
    M = "M"
    EFConstruction = "efConstruction"
    ef_construction = "ef_construction"
    ef_construct = "ef_construct"
    EF = "ef"
    hnsw_ef = "hnsw_ef"
    SearchList = "search_list"
    ef_search = "ef_search"
    rerank = "rerank"
    code_bits = "code_bits"
    residual_bits = "residual_bits"
    threads = "threads"
    quantize_type = "quantize_type"
    is_using_refiner = "is_using_refiner"
    ef_runtime = "ef_runtime"
    Nlist = "nlist"
    Nprobe = "nprobe"
    MaxConnections = "maxConnections"
    numCandidates = "num_candidates"
    lists = "lists"
    probes = "probes"
    epsilon = "epsilon"
    quantizationType = "quantization_type"
    quantizationRatio = "quantization_ratio"
    tableQuantizationType = "table_quantization_type"
    reranking = "reranking"
    rerankingMetric = "reranking_metric"
    quantizedFetchLimit = "quantized_fetch_limit"
    m = "m"
    nbits = "nbits"
    nrq = "nrq"
    intermediate_graph_degree = "intermediate_graph_degree"
    graph_degree = "graph_degree"
    itopk_size = "itopk_size"
    team_size = "team_size"
    search_width = "search_width"
    min_iterations = "min_iterations"
    max_iterations = "max_iterations"
    build_algo = "build_algo"
    cache_dataset_on_device = "cache_dataset_on_device"
    refine_ratio = "refine_ratio"
    refine = "refine"
    refine_type = "refine_type"
    refine_k = "refine_k"
    rbq_bits_query = "rbq_bits_query"
    sq_type = "sq_type"
    with_raw_data = "with_raw_data"
    reorder_k = "reorder_k"
    level = "level"
    maintenance_work_mem = "maintenance_work_mem"
    max_parallel_workers = "max_parallel_workers"
    storage_layout = "storage_layout"
    num_neighbors = "num_neighbors"
    max_neighbors = "max_neighbors"
    quantized_fetch_limit = "quantized_fetch_limit"
    pq_param_num_chunks = "pq_param_num_chunks"
    reranking_metric = "reranking_metric"
    l_value_ib = "l_value_ib"
    l_value_is = "l_value_is"
    search_list_size = "search_list_size"
    max_degree = "max_degree"
    build_list_size = "build_list_size"
    pq_chunk_num = "pq_chunk_num"
    max_alpha = "max_alpha"
    num_dimensions = "num_dimensions"
    num_bits_per_dimension = "num_bits_per_dimension"
    query_search_list_size = "query_search_list_size"
    query_rescore = "query_rescore"
    numLeaves = "num_leaves"
    quantizer = "quantizer"
    enablePca = "enable_pca"
    maxNumLevels = "max_num_levels"
    numLeavesToSearch = "num_leaves_to_search"
    maxTopNeighborsBufferSize = "max_top_neighbors_buffer_size"
    preReorderingNumNeigbors = "pre_reordering_num_neighbors"
    numSearchThreads = "num_search_threads"
    maxNumPrefetchDatasets = "max_num_prefetch_datasets"
    storage_engine = "storage_engine"
    max_cache_size = "max_cache_size"
    num_partitions = "num_partitions"
    num_sub_vectors = "num_sub_vectors"
    sample_rate = "sample_rate"
    index_thread_qty_during_force_merge = "index_thread_qty_during_force_merge"
    number_of_indexing_clients = "number_of_indexing_clients"
    number_of_shards = "number_of_shards"
    number_of_replicas = "number_of_replicas"
    index_thread_qty = "index_thread_qty"
    engine_name = "engine_name"
    metric_type_name = "metric_type_name"
    mongodb_quantization_type = "quantization"
    mongodb_num_candidates_ratio = "num_candidates_ratio"
    mongodb_exact = "exact"
    use_partition_key = "use_partition_key"
    force_merge_enabled = "force_merge_enabled"
    force_merge_target_size_mb = "force_merge_target_size_mb"
    refresh_interval = "refresh_interval"
    use_rescore = "use_rescore"
    oversample_ratio = "oversample_ratio"
    use_routing = "use_routing"
    replication_type = "replication_type"
    knn_derived_source_enabled = "knn_derived_source_enabled"
    memory_optimized_search = "memory_optimized_search"
    on_disk = "on_disk"
    compression_level = "compression_level"
    oversample_factor = "oversample_factor"
    confidence_interval = "confidence_interval"
    clip = "clip"

    # OceanBase IVF parameters
    sample_per_nlist = "sample_per_nlist"
    ivf_nprobes = "ivf_nprobes"

    # CockroachDB parameters
    min_partition_size = "min_partition_size"
    max_partition_size = "max_partition_size"
    build_beam_size = "build_beam_size"
    vector_search_beam_size = "vector_search_beam_size"

    dataset_with_size_type = "dataset_with_size_type"
    filter_rate = "filter_rate"
    payload_profile = "payload_profile"
    insert_rate = "insert_rate"
    search_stages = "search_stages"
    concurrencies = "concurrencies"
    optimize_after_write = "optimize_after_write"
    read_dur_after_write = "read_dur_after_write"

    # PolarDB parameters
    insert_workers = "insert_workers"
    post_load_index = "post_load_index"
    pq_nbits = "pq_nbits"

    # PolarDB for PostgreSQL parameters
    hnsw_quantization = "hnsw_quantization"
    train_samples = "train_samples"
    quantization_nbits = "quantization_nbits"
    graph_cache = "graph_cache"
    graph_cache_timeout = "graph_cache_timeout"
    iterative_scan = "iterative_scan"

    # PolarDB-X parameters
    hnsw_cache_size = "hnsw_cache_size"
    wait_timeout = "wait_timeout"
    preload = "preload"

    # Lindorm parameters
    efSearch = "efSearch"
    pq_m = "pq_m"
    centroids_hnsw_M = "centroids_hnsw_M"
    centroids_hnsw_efConstruction = "centroids_hnsw_efConstruction"
    centroids_hnsw_efSearch = "centroids_hnsw_efSearch"
    filter_type = "filter_type"
    reorder_factor = "reorder_factor"
    client_refactor = "client_refactor"
    k_expand_scope = "k_expand_scope"
    exbits = "exbits"
    number_of_regions = "number_of_regions"

    # ADBPG parameters
    hnsw_m = "hnsw_m"
    algorithm = "algorithm"
    rabitq_bits = "rabitq_bits"
    quantize_rescore_amp = "quantize_rescore_amp"
    nova_adaptive_gamma = "nova_adaptive_gamma"
    max_scan_points = "max_scan_points"
    auto_reduction = "auto_reduction"

    # SeekDB parameters
    reset_resource_limits = "reset_resource_limits"

    # LanceDB scalar index, independent of the vector index selection.
    scalar_index = "scalar_index"
    scalar_column = "scalar_column"

    # PgSVS (vamana) parameters
    alpha = "alpha"
    compression_type = "compression_type"
    compression_primary = "compression_primary"
    compression_secondary = "compression_secondary"
    build_window_size = "build_window_size"
    search_window_size = "search_window_size"
    use_search_history = "use_search_history"
    leanvec_dims = "leanvec_dims"
    normalize_cosine = "normalize_cosine"


class CustomizedCase(BaseModel):
    pass


class ConcurrencySearchConfig(BaseModel):
    num_concurrency: list[int] = config.NUM_CONCURRENCY
    concurrency_duration: int = config.CONCURRENCY_DURATION
    concurrency_timeout: int = config.CONCURRENCY_TIMEOUT
    serial_cooldown: float = config.SERIAL_COOLDOWN


class CaseConfig(BaseModel):
    """cases, dataset, test cases, filter rate, params"""

    case_id: CaseType
    custom_case: dict | None = None
    payload_profile: PayloadProfile | None = None
    k: int | None = config.K_DEFAULT
    nq: PositiveInt = 1  # Concurrent search only; serial latency and recall always use one query per request.
    concurrency_search_config: ConcurrencySearchConfig = ConcurrencySearchConfig()

    @field_validator("k")
    @classmethod
    def validate_k(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            msg = f"K must be positive, got {value}"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_case_k(self) -> Self:
        if self.case_id == CaseType.Performance and self.k is not None:
            case = self.case_id.case_cls(self.custom_case)
            max_k = case.dataset.max_search_k(case.filters)
            if max_k is not None and self.k > max_k:
                msg = f"{case.dataset.data.name} supports K from 1 to {max_k}, got {self.k}"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_payload_profile(self) -> Self:
        if self.payload_profile is None:
            return self

        case_cls = type2case[self.case_id]
        if not issubclass(case_cls, PerformanceCase):
            msg = "Top-level payload_profile is only supported for PerformanceCase cases"
            raise ValueError(msg)  # noqa: TRY004

        legacy_profile = (self.custom_case or {}).get("payload_profile")
        if legacy_profile is not None and PayloadProfile(legacy_profile) != self.payload_profile:
            msg = "Top-level payload_profile conflicts with custom_case payload_profile"
            raise ValueError(msg)
        return self

    '''
    @property
    def k(self):
        """K search parameter, default is config.K_DEFAULT"""
        return self._k

    #
    @k.setter
    def k(self, value):
        self._k = value
    '''

    def __hash__(self) -> int:
        return hash(self.model_dump_json())

    @property
    def case(self) -> Case:
        custom_case = dict(self.custom_case or {})
        if self.payload_profile is not None:
            custom_case["payload_profile"] = self.payload_profile
        return self.case_id.case_cls(custom_case or None)

    @property
    def case_name(self) -> str:
        return self.case.name


class TaskStage(StrEnum):
    """Enumerations of various stages of the task"""

    DROP_OLD = "drop_old"
    LOAD = "load"
    SEARCH_SERIAL = "search_serial"
    SEARCH_CONCURRENT = "search_concurrent"

    def __repr__(self) -> str:
        return str.__repr__(self.value)


# TODO: Add CapacityCase enums and adjust TaskRunner to utilize
ALL_TASK_STAGES = [
    TaskStage.DROP_OLD,
    TaskStage.LOAD,
    TaskStage.SEARCH_SERIAL,
    TaskStage.SEARCH_CONCURRENT,
]


class TaskConfig(BaseModel):
    db: DB
    db_config: DBConfig
    db_case_config: DBCaseConfig
    case_config: CaseConfig
    stages: list[TaskStage] = ALL_TASK_STAGES
    load_concurrency: int = config.LOAD_CONCURRENCY
    insert_batch_size: PositiveInt = config.DEFAULT_INSERT_BATCH_SIZE

    @model_validator(mode="after")
    def validate_supported_workload(self) -> Self:
        unsupported = {
            CaseType.CapacityDim128,
            CaseType.CapacityDim960,
            CaseType.StreamingPerformanceCase,
            CaseType.StreamingCustomDataset,
        }
        if self.db is DB.Warm and (
            self.case_config.case_id in unsupported or not self.db.supports_case_label(self.case_config.case.label)
        ):
            msg = f"{self.db.value} supports only performance cases; streaming and capacity cases are unsupported"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_streaming_insert_rate(self) -> Self:
        streaming_case_types = {
            CaseType.StreamingPerformanceCase,
            CaseType.StreamingCustomDataset,
        }
        if self.case_config.case_id not in streaming_case_types:
            return self

        custom_case = self.case_config.custom_case or {}
        insert_rate = custom_case.get("insert_rate", config.DEFAULT_STREAMING_INSERT_RATE)
        if not isinstance(insert_rate, int) or isinstance(insert_rate, bool) or insert_rate <= 0:
            raise ValueError("streaming insert_rate must be a positive integer")

        rate_is_too_low = insert_rate < self.insert_batch_size
        rate_is_divisible = insert_rate % self.insert_batch_size == 0

        if rate_is_too_low:
            msg = (
                f"streaming insert_rate ({insert_rate}) must be greater than or equal to "
                f"insert_batch_size ({self.insert_batch_size})"
            )
            raise ValueError(msg)
        if not rate_is_divisible:
            msg = (
                f"streaming insert_rate ({insert_rate}) must be divisible by "
                f"insert_batch_size ({self.insert_batch_size})"
            )
            raise ValueError(msg)
        return self

    @property
    def db_name(self):
        db_name = f"{self.db.value}"
        db_label = self.db_config.db_label
        if db_label:
            db_name += f"-{db_label}"
        version = self.db_config.version
        if version:
            db_name += f"-{version}"
        return db_name


class ResultLabel(Enum):
    NORMAL = ":)"
    FAILED = "x"
    OUTOFRANGE = "?"


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    distribution: Literal["id", "ood"] | None = None
    source: DatasetSource
    repository: str | None = None
    filename: str | None = None
    revision: str | None = None
    source_distance: str | None = None
    metric_type: MetricType | None = None
    point_type: str | None = None


class CaseResult(BaseModel):
    metrics: Metric
    task_config: TaskConfig
    label: ResultLabel = ResultLabel.NORMAL
    dataset_metadata: DatasetMetadata | None = None


class TestResult(BaseModel):
    run_id: str
    task_label: str
    results: list[CaseResult]

    file_fmt: str = "result_{}_{}_{}.json"  # result_20230718_statndard_milvus.json
    timestamp: float = 0.0
    sensitive_output_fields: ClassVar[set[str]] = {"api_key", "password", "token"}

    @classmethod
    def _redact_sensitive_fields(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    "**********"
                    if isinstance(key, str) and key.lower() in cls.sensitive_output_fields and item
                    else cls._redact_sensitive_fields(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [cls._redact_sensitive_fields(item) for item in value]
        return value

    @staticmethod
    def _output_metrics_for_case(case_result: CaseResult) -> dict:
        metrics = asdict(case_result.metrics)
        case_id = case_result.task_config.case_config.case_id

        if case_id == CaseType.CloudInsertCase:
            return {
                "inserted_count": metrics["inserted_count"],
                "insert_rows_per_second": metrics["insert_rows_per_second"],
                "insert_completion_seconds": metrics["insert_completion_seconds"],
                "searchable_after_insert_seconds": metrics["searchable_after_insert_seconds"],
                "indexed_after_searchable_seconds": metrics["indexed_after_searchable_seconds"],
                "additional_parameters": metrics["additional_parameters"],
            }

        if case_id == CaseType.CloudColdLatencyCase:
            return {
                "insert_duration": metrics["insert_duration"],
                "optimize_duration": metrics["optimize_duration"],
                "load_duration": metrics["load_duration"],
                "payload_profile": metrics["payload_profile"],
                "payload_estimated_bytes_per_query": metrics["payload_estimated_bytes_per_query"],
                "cold_latency": metrics["additional_parameters"].get("cold_latency", {}),
            }

        return metrics

    @staticmethod
    def _output_case_config_for_case(case_result: CaseResult) -> dict:
        case_config = case_result.task_config.case_config

        if case_config.case_id in {CaseType.CloudInsertCase, CaseType.CloudColdLatencyCase}:
            return {
                "case_id": case_config.case_id.value,
                "custom_case": case_config.custom_case,
            }

        return case_config.model_dump(mode="json")

    def model_dump_for_output(self) -> dict:
        output = self.model_dump(mode="json", serialize_as_any=True)
        for idx, case_result in enumerate(self.results):
            output["results"][idx]["metrics"] = self._output_metrics_for_case(case_result)
            output["results"][idx]["task_config"]["case_config"] = self._output_case_config_for_case(case_result)
        return self._redact_sensitive_fields(output)

    def flush(self):
        db2case = self.get_db_results()
        timestamp = datetime.combine(date.today(), datetime.min.time()).timestamp()
        result_root = config.RESULTS_LOCAL_DIR
        for db, result in db2case.items():
            self.write_db_file(
                result_dir=result_root.joinpath(db.value),
                partial=TestResult(
                    run_id=self.run_id,
                    task_label=self.task_label,
                    results=result,
                    timestamp=timestamp,
                ),
                db=db.value.lower(),
            )

    def get_db_results(self) -> dict[DB, CaseResult]:
        db2case = {}
        for res in self.results:
            if res.task_config.db in db2case:
                db2case[res.task_config.db].append(res)
            else:
                db2case[res.task_config.db] = [res]
        return db2case

    def write_db_file(self, result_dir: pathlib.Path, partial: Self, db: str):
        if not result_dir.exists():
            log.info(f"local result directory not exist, creating it: {result_dir}")
            result_dir.mkdir(parents=True)

        file_name = self.file_fmt.format(date.today().strftime("%Y%m%d"), partial.task_label, db)
        result_file = result_dir.joinpath(file_name)
        if result_file.exists():
            log.warning(f"Replacing existing result with the same file_name: {result_file}")

        log.info(f"write results to disk {result_file}")
        with pathlib.Path(result_file).open("w") as f:
            f.write(ujson.dumps(partial.model_dump_for_output(), indent=2))
            f.write("\n")

    def get_case_config(case_config: CaseConfig) -> dict[CaseConfig]:
        if case_config["case_id"] in {6, 7, 8, 9, 12, 13, 14, 15}:
            case_instance = type2case[CaseType(case_config["case_id"])]()
            custom_case = case_config["custom_case"]
            if custom_case is None:
                custom_case = {}
            custom_case["filter_rate"] = case_instance.filter_rate
            for dataset, size_type in DatasetWithSizeMap.items():
                if case_instance.dataset == size_type:
                    custom_case["dataset_with_size_type"] = dataset
                    break
            case_config["case_id"] = CaseType.NewIntFilterPerformanceCase
            case_config["custom_case"] = custom_case
        return case_config

    @classmethod
    def read_file(cls, full_path: pathlib.Path, trans_unit: bool = False) -> Self:  # noqa: PLR0912
        if not full_path.exists():
            msg = f"No such file: {full_path}"
            raise ValueError(msg)

        with pathlib.Path(full_path).open("r") as f:
            test_result = ujson.loads(f.read())
            if "task_label" not in test_result:
                test_result["task_label"] = test_result["run_id"]
            for case_result in test_result["results"]:
                task_config = case_result.get("task_config")
                case_config = task_config.get("case_config")
                metrics = case_result.get("metrics")
                db = DB(task_config.get("db"))
                if "insert_batch_size" not in task_config:
                    insert_batch_size = None
                    if CaseType(case_config.get("case_id")) == CaseType.CloudInsertCase:
                        custom_case = case_config.get("custom_case") or {}
                        insert_batch_size = custom_case.get("batch_size")
                    if insert_batch_size is None and metrics:
                        additional_parameters = metrics.get("additional_parameters") or {}
                        insert_batch_size = additional_parameters.get(
                            "insert_batch_size",
                            additional_parameters.get("num_per_batch"),
                        )
                    if insert_batch_size is not None:
                        task_config["insert_batch_size"] = insert_batch_size

                task_config["db_config"] = db.config_cls(**task_config["db_config"])
                # Safely instantiate DBCaseConfig (fallback to EmptyDBCaseConfig on None)
                raw_case_cfg = task_config.get("db_case_config") or {}
                index_value = raw_case_cfg.get("index", None)

                # Handle FTS cases
                if case_config.get("case_id") == CaseType.FTSBm25Performance.value:
                    index_value = IndexType.FTS
                try:
                    task_config["db_case_config"] = db.case_config_cls(index_type=index_value)(**raw_case_cfg)
                except Exception:
                    log.exception(f"Couldn't get class for index '{index_value}' ({full_path})")
                    task_config["db_case_config"] = EmptyDBCaseConfig(**raw_case_cfg)

                task_config["case_config"] = cls.get_case_config(case_config=case_config)
                case_result["task_config"] = task_config
                if (
                    metrics
                    and CaseType(case_config.get("case_id")) == CaseType.CloudColdLatencyCase
                    and "cold_latency" in metrics
                ):
                    metrics.setdefault("additional_parameters", {})["cold_latency"] = metrics.pop("cold_latency")

                if trans_unit and metrics:
                    if "max_load_count" in metrics:
                        cur_max_count = metrics["max_load_count"]
                        metrics["max_load_count"] = cur_max_count / 1000 if int(cur_max_count) > 0 else cur_max_count

                    if "serial_latency_p99" in metrics:
                        cur_latency = metrics["serial_latency_p99"]
                        metrics["serial_latency_p99"] = cur_latency * 1000 if cur_latency > 0 else cur_latency

                    # Handle P95 latency for backward compatibility with existing result files.
                    if "serial_latency_p95" in metrics:
                        cur_latency_p95 = metrics["serial_latency_p95"]
                        metrics["serial_latency_p95"] = (
                            cur_latency_p95 * 1000 if cur_latency_p95 > 0 else cur_latency_p95
                        )
                    elif "serial_latency_p99" in metrics:
                        metrics["serial_latency_p95"] = 0.0

                    if "serial_latency_p50" in metrics:
                        cur_latency_p50 = metrics["serial_latency_p50"]
                        metrics["serial_latency_p50"] = (
                            cur_latency_p50 * 1000 if cur_latency_p50 > 0 else cur_latency_p50
                        )
            return TestResult.model_validate(test_result)

    def display(self, dbs: list[DB] | None = None):
        filter_list = dbs if dbs and isinstance(dbs, list) else None
        sorted_results = sorted(
            self.results,
            key=lambda x: (
                x.task_config.db.name,
                x.task_config.db_config.db_label,
                x.task_config.case_config.case_name,
            ),
            reverse=True,
        )

        filtered_results = [r for r in sorted_results if not filter_list or r.task_config.db not in filter_list]
        if len(filtered_results) == 0:
            return

        def append_return(x: any, y: any):
            x.append(y)
            return x

        max_db = max(map(len, [f.task_config.db.name for f in filtered_results]))
        max_db_labels = max(map(len, [f.task_config.db_config.db_label for f in filtered_results])) + 3
        max_case = max(map(len, [f.task_config.case_config.case_name for f in filtered_results]))
        max_load_dur = max(map(len, [str(f.metrics.load_duration) for f in filtered_results])) + 3
        max_qps = max(map(len, [str(f.metrics.qps) for f in filtered_results])) + 3
        max_recall = max(map(len, [str(f.metrics.recall) for f in filtered_results])) + 3

        max_db_labels = 8 if max_db_labels < 8 else max_db_labels
        max_load_dur = 11 if max_load_dur < 11 else max_load_dur
        max_qps = 10 if max_qps < 10 else max_qps
        max_recall = 13 if max_recall < 13 else max_recall

        LENGTH = (  # noqa: N806
            max_db,
            max_db_labels,
            max_case,
            len(self.task_label),
            max_load_dur,
            max_qps,
            15,
            15,
            max_recall,
            14,
            5,
        )

        DATA_FORMAT = (  # noqa: N806
            f"%-{max_db}s | %-{max_db_labels}s %-{max_case}s %-{len(self.task_label)}s"
            f" | %-{max_load_dur}s %-{max_qps}s %-15s %-15s %-{max_recall}s %-14s"
            f" | %-5s"
        )

        TITLE = DATA_FORMAT % (  # noqa: N806
            "DB",
            "db_label",
            "case",
            "label",
            "load_dur",
            "qps",
            "latency(p99)",
            "latency(p95)",
            "recall",
            "max_load_count",
            "label",
        )
        SPLIT = DATA_FORMAT % tuple(map(lambda x: "-" * x, LENGTH))  # noqa: C417, N806
        SUMMARY_FORMAT = ("Task summary: run_id=%s, task_label=%s") % (  # noqa: N806
            self.run_id[:5],
            self.task_label,
        )
        fmt = [SUMMARY_FORMAT, TITLE, SPLIT]

        for f in filtered_results:
            fmt.append(
                DATA_FORMAT
                % (
                    f.task_config.db.name,
                    f.task_config.db_config.db_label,
                    f.task_config.case_config.case_name,
                    self.task_label,
                    f.metrics.load_duration,
                    f.metrics.qps,
                    f.metrics.serial_latency_p99,
                    f.metrics.serial_latency_p95,
                    f.metrics.recall,
                    f.metrics.max_load_count,
                    f.label.value,
                ),
            )

        tmp_logger = logging.getLogger("no_color")
        for f in fmt:
            tmp_logger.info(f)
