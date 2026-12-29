import typing
from enum import Enum, IntEnum

from pydantic import BaseModel, Field

from vectordb_bench.backend.cases import CaseLabel, CaseType, PerformanceCase
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType, MetricType, SQType
from vectordb_bench.backend.clients.polardb_pg.config import DEFAULT_GRAPH_CACHE_TIMEOUT_SECONDS
from vectordb_bench.backend.dataset import (
    LAION_INT_FILTER_SEARCH_WIDTHS,
    DatasetManager,
    DatasetWithSizeType,
    FtsDatasetWithSizeType,
    get_registered_datasets,
)
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.frontend.components.custom.getCustomConfig import get_custom_configs
from vectordb_bench.models import CaseConfig, CaseConfigParamType

MAX_STREAMLIT_INT = (1 << 53) - 1

DB_LIST = [d for d in DB if d != DB.Test]
FTS_SUPPORTED_DBS = {DB.Milvus, DB.ZillizCloud, DB.ElasticCloud, DB.OSSOpenSearch, DB.Vespa, DB.TurboPuffer}
VECTOR_PAYLOAD_SUPPORTED_DBS = {DB.Milvus, DB.ZillizCloud}


def get_payload_profile_options(active_dbs: list[DB]) -> list[PayloadProfile]:
    profiles = [PayloadProfile.IDS_ONLY]
    if active_dbs and all(db in VECTOR_PAYLOAD_SUPPORTED_DBS for db in active_dbs):
        profiles.append(PayloadProfile.VECTOR)
    return profiles


class Delimiter(Enum):
    Line = "line"


class BatchCaseConfig(BaseModel):
    label: str = ""
    description: str = ""
    cases: list[CaseConfig] = []


class InputType(IntEnum):
    Text = 20001
    Number = 20002
    Option = 20003
    Float = 20004
    Bool = 20005


class ConfigInput(BaseModel):
    label: CaseConfigParamType
    inputType: InputType = InputType.Text
    inputConfig: dict = {}
    inputHelp: str = ""
    displayLabel: str = ""


class CaseConfigInput(ConfigInput):
    # todo type should be a function
    isDisplayed: typing.Any = lambda config: True


class UICaseItem(BaseModel):
    isLine: bool = False
    key: str = ""
    label: str = ""
    description: str = ""
    cases: list[CaseConfig] = []
    caseLabel: CaseLabel = CaseLabel.Performance
    supportedDbs: list[DB] | None = None
    extra_custom_case_config_inputs: list[ConfigInput] = []
    tmp_custom_config: dict = dict()
    payload_profiles: list[PayloadProfile] = Field(default_factory=lambda: [PayloadProfile.IDS_ONLY])

    def __init__(
        self,
        isLine: bool = False,
        cases: list[CaseConfig] = None,
        label: str = "",
        description: str = "",
        caseLabel: CaseLabel = CaseLabel.Performance,
        **kwargs,
    ):
        if isLine is True:
            super().__init__(isLine=True, **kwargs)
        if cases is None:
            cases = []
        elif len(cases) == 1:
            c = cases[0].case
            super().__init__(
                label=label if label else c.name,
                description=description if description else c.description,
                cases=cases,
                caseLabel=caseLabel,
                **kwargs,
            )
        else:
            super().__init__(
                label=label,
                description=description,
                cases=cases,
                caseLabel=caseLabel,
                **kwargs,
            )

    def __hash__(self) -> int:
        return hash(self.key if self.key else self.label)

    @property
    def supports_payload_profiles(self) -> bool:
        return bool(self.cases) and all(isinstance(case.case, PerformanceCase) for case in self.cases)

    def get_cases(self) -> list[CaseConfig]:
        cases = self.cases
        if self.extra_custom_case_config_inputs:
            cases = [
                CaseConfig(
                    case_id=case.case_id,
                    k=case.k,
                    concurrency_search_config=case.concurrency_search_config,
                    custom_case={**(case.custom_case or {}), **self.tmp_custom_config},
                )
                for case in cases
            ]
        if not self.supports_payload_profiles:
            return cases
        return [
            CaseConfig.model_validate({**case.model_dump(), "payload_profile": payload_profile})
            for case in cases
            for payload_profile in self.payload_profiles
        ]

    def supports_dbs(self, dbs: list[DB]) -> bool:
        labels = {case.case.label for case in self.cases} or {self.caseLabel}
        if any(not db.supports_case_label(label) for db in dbs for label in labels):
            return False
        if self.supportedDbs is None:
            return True
        return all(db in self.supportedDbs for db in dbs)


class UICaseItemCluster(BaseModel):
    label: str = ""
    uiCaseItems: list[UICaseItem] = []


def get_selectable_case_items(caseCluster: UICaseItemCluster, activedDbList: list[DB]) -> list[UICaseItem]:
    return [uiCaseItem for uiCaseItem in caseCluster.uiCaseItems if uiCaseItem.supports_dbs(activedDbList)]


def get_custom_case_items() -> list[UICaseItem]:
    custom_configs = get_custom_configs()
    return [
        UICaseItem(
            label=f"{custom_config.dataset_config.name} - None Filter",
            cases=[
                CaseConfig(
                    case_id=CaseType.PerformanceCustomDataset,
                    custom_case={
                        **custom_config.model_dump(),
                        "use_filter": False,
                    },
                )
            ],
        )
        for custom_config in custom_configs
    ] + [
        UICaseItem(
            label=f"{custom_config.dataset_config.name} - Filter",
            description=(
                f'[Batch Cases] This case evaluate search performance under filtering constraints like "color==red."'
                f"Vdbbench provides an additional column of randomly distributed labels with fixed proportions, "
                f"such as [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]. "
                f"Essentially, vdbbench will test each filter label in your own dataset to"
                " assess the vector database's search performance across different filtering conditions."
            ),
            cases=[
                CaseConfig(
                    case_id=CaseType.PerformanceCustomDataset,
                    custom_case={
                        **custom_config.model_dump(),
                        "use_filter": True,
                        "label_percentage": label_percentage,
                    },
                )
                for label_percentage in custom_config.dataset_config.label_percentages
            ],
        )
        for custom_config in custom_configs
        if custom_config.dataset_config.label_percentages
    ]


def generate_normal_cases(case_id: CaseType, custom_case: dict | None = None) -> list[CaseConfig]:
    return [CaseConfig(case_id=case_id, custom_case=custom_case)]


def generate_fts_case(dataset_with_size_type: FtsDatasetWithSizeType) -> CaseConfig:
    return CaseConfig(
        case_id=CaseType.FTSBm25Performance,
        custom_case={"dataset_with_size_type": dataset_with_size_type.value},
    )


def get_fts_case_items() -> list[UICaseItem]:
    dataset_with_size_types = list(FtsDatasetWithSizeType)
    return [
        UICaseItem(
            label=f"FTS BM25 Performance - {dataset_with_size_type.value}",
            description=(
                f"This case tests native BM25 full-text search performance on {dataset_with_size_type.value}. "
                "It measures index building time, recall, serial latency, and search QPS."
            ),
            cases=[generate_fts_case(dataset_with_size_type)],
            caseLabel=CaseLabel.FullTextSearchPerformance,
            supportedDbs=list(FTS_SUPPORTED_DBS),
        )
        for dataset_with_size_type in dataset_with_size_types
    ]


def get_vibe_case_items() -> list[UICaseItem]:
    def item(manager: DatasetManager) -> UICaseItem:
        data = manager.data
        return UICaseItem(
            label=f"{data.name} ({data.distribution.upper()}, {data.metric_type.value}, {data.dim}D)",
            description=f"VIBE {data.modality} dataset with {data.size:,} corpus vectors.",
            cases=[
                CaseConfig(
                    case_id=CaseType.Performance,
                    custom_case={"dataset_name": data.name},
                )
            ],
        )

    return [item(manager) for manager in get_registered_datasets(family="VIBE")]


def get_vdbbench_multimodal_case_items() -> list[UICaseItem]:
    def item(manager: DatasetManager) -> UICaseItem:
        data = manager.data
        return UICaseItem(
            label=f"{data.name} ({data.metric_type.value}, {data.dim}D)",
            description=f"VDBBench multimodal dataset with {data.size:,} corpus vectors.",
            cases=[
                CaseConfig(
                    case_id=CaseType.Performance,
                    custom_case={"dataset_name": data.name},
                )
            ],
        )

    return [item(manager) for manager in get_registered_datasets(family="VDBBench")]


def get_custom_case_cluter() -> UICaseItemCluster:
    return UICaseItemCluster(label="Custom Search Performance Test", uiCaseItems=get_custom_case_items())


def get_custom_streaming_case_items() -> list[UICaseItem]:
    from vectordb_bench.frontend.components.custom.getCustomConfig import get_custom_streaming_configs

    custom_streaming_configs = get_custom_streaming_configs()
    return [
        UICaseItem(
            label=f"{custom_config.dataset_config.name} - Streaming",
            description=f"Streaming test with custom dataset: {custom_config.dataset_config.name}",
            cases=[
                CaseConfig(
                    case_id=CaseType.StreamingCustomDataset,
                    custom_case={
                        "description": custom_config.description,
                        "dataset_config": custom_config.dataset_config.model_dump(),
                    },
                )
            ],
            caseLabel=CaseLabel.Streaming,
            extra_custom_case_config_inputs=custom_streaming_config_with_custom_dataset,
        )
        for custom_config in custom_streaming_configs
    ]


def get_custom_streaming_case_cluster() -> UICaseItemCluster:
    return UICaseItemCluster(label="Custom Streaming Test", uiCaseItems=get_custom_streaming_case_items())


def generate_custom_streaming_case() -> CaseConfig:
    return CaseConfig(
        case_id=CaseType.StreamingPerformanceCase,
        custom_case=dict(),
    )


custom_streaming_config: list[ConfigInput] = [
    ConfigInput(
        label=CaseConfigParamType.dataset_with_size_type,
        displayLabel="dataset",
        inputType=InputType.Option,
        inputConfig=dict(options=[dataset.value for dataset in DatasetWithSizeType]),
    ),
    ConfigInput(
        label=CaseConfigParamType.insert_rate,
        displayLabel="Streaming Insert Rate",
        inputType=InputType.Number,
        inputConfig=dict(step=100, min=1, max=MAX_STREAMLIT_INT, value=500),
        inputHelp="Fixed streaming insertion rate (rows/s); must be at least and divisible by Insert Batch Size.",
    ),
    ConfigInput(
        label=CaseConfigParamType.search_stages,
        inputType=InputType.Text,
        inputConfig=dict(value="[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"),
        inputHelp="0<=stage<1.0; do search test when inserting a specified amount of data.",
    ),
    ConfigInput(
        label=CaseConfigParamType.concurrencies,
        inputType=InputType.Text,
        inputConfig=dict(value="[5, 10, 20]"),
        inputHelp="concurrent num of search test while insertion; record max-qps.",
    ),
    ConfigInput(
        label=CaseConfigParamType.optimize_after_write,
        inputType=InputType.Option,
        inputConfig=dict(options=[True, False]),
        inputHelp="whether to optimize after inserting all data",
    ),
    ConfigInput(
        label=CaseConfigParamType.read_dur_after_write,
        inputType=InputType.Number,
        inputConfig=dict(step=10, min=30, max=360_000, value=30),
        inputHelp="search test duration after inserting all data",
    ),
]

# Config for custom streaming tests (with custom dataset from JSON)
# Filter out the dataset_with_size_type from the existing config
custom_streaming_config_with_custom_dataset: list[ConfigInput] = [
    config for config in custom_streaming_config if config.label != CaseConfigParamType.dataset_with_size_type
]


def generate_label_filter_cases(dataset_with_size_type: DatasetWithSizeType) -> list[CaseConfig]:
    label_percentages = dataset_with_size_type.get_manager().data.scalar_label_percentages
    return [
        CaseConfig(
            case_id=CaseType.LabelFilterPerformanceCase,
            custom_case=dict(dataset_with_size_type=dataset_with_size_type, label_percentage=label_percentage),
        )
        for label_percentage in label_percentages
    ]


def generate_int_filter_cases(
    dataset_with_size_type: DatasetWithSizeType,
    filter_rates: typing.Iterable[float] | None = None,
) -> list[CaseConfig]:
    if filter_rates is None:
        filter_rates = dataset_with_size_type.get_manager().data.scalar_int_rates
    return [
        CaseConfig(
            case_id=CaseType.NewIntFilterPerformanceCase,
            custom_case=dict(dataset_with_size_type=dataset_with_size_type, filter_rate=filter_rate),
        )
        for filter_rate in filter_rates
    ]


def generate_laion_large_topk_filter_items() -> list[UICaseItem]:
    rates_by_max_k: dict[int, list[float]] = {}
    for filter_rate, widths in LAION_INT_FILTER_SEARCH_WIDTHS.items():
        rates_by_max_k.setdefault(widths[-1], []).append(filter_rate)

    return [
        UICaseItem(
            label=f"Large LAION Int-Filter - K up to {max_k:,}",
            description="Filter rates: " + ", ".join(f"{rate * 100:g}%" for rate in filter_rates),
            cases=generate_int_filter_cases(DatasetWithSizeType.LAIONLarge, filter_rates),
        )
        for max_k, filter_rates in rates_by_max_k.items()
    ]


UI_CASE_CLUSTERS: list[UICaseItemCluster] = [
    UICaseItemCluster(
        label="Search Performance Test",
        uiCaseItems=[
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D100M)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D10M)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D1M)),
            UICaseItem(isLine=True),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1024D1M)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1024D10M)),
            UICaseItem(isLine=True),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D5M)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D500K)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D50K)),
        ],
    ),
    UICaseItemCluster(
        label="Int-Filter Search Performance Test",
        uiCaseItems=[
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D10M1P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D10M99P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D1M1P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance768D1M99P)),
            UICaseItem(isLine=True),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D5M1P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D5M99P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D500K1P)),
            UICaseItem(cases=generate_normal_cases(CaseType.Performance1536D500K99P)),
        ],
    ),
    UICaseItemCluster(
        label="VIBE Search Performance",
        uiCaseItems=get_vibe_case_items(),
    ),
    UICaseItemCluster(
        label="VDBBench Multimodal Search Performance",
        uiCaseItems=get_vdbbench_multimodal_case_items(),
    ),
    UICaseItemCluster(
        label="New-Int-Filter Search Performance Test",
        uiCaseItems=generate_laion_large_topk_filter_items()
        + [
            UICaseItem(
                label=f"Int-Filter Search Performance Test - {dataset_with_size_type.value}",
                description=(
                    f"[Batch Cases]These cases test the search performance of a vector database "
                    f"with dataset {dataset_with_size_type.value}"
                    f"under filtering rates of {dataset_with_size_type.get_manager().data.scalar_int_rates}, at varying parallel levels."
                    f"Results will show index building time, recall, and maximum QPS."
                ),
                cases=generate_int_filter_cases(dataset_with_size_type),
            )
            for dataset_with_size_type in [
                DatasetWithSizeType.CohereMedium,
                DatasetWithSizeType.CohereLarge,
                DatasetWithSizeType.OpenAIMedium,
                DatasetWithSizeType.OpenAILarge,
                DatasetWithSizeType.BioasqMedium,
                DatasetWithSizeType.BioasqLarge,
            ]
        ],
    ),
    UICaseItemCluster(
        label="Label-Filter Search Performance Test",
        uiCaseItems=[
            UICaseItem(
                label=f"Label-Filter Search Performance Test - {dataset_with_size_type.value}",
                description=(
                    f'[Batch Cases] These cases evaluate search performance under filtering constraints like "color==red." '
                    "Vdbbench provides an additional column of randomly distributed labels with fixed proportions, "
                    f"such as {dataset_with_size_type.get_manager().data.scalar_label_percentages}. "
                    f"Essentially, vdbbench will test each filter label in {dataset_with_size_type.value} to "
                    "assess the vector database's search performance across different filtering conditions. "
                ),
                cases=generate_label_filter_cases(dataset_with_size_type),
            )
            for dataset_with_size_type in DatasetWithSizeType
        ],
    ),
    UICaseItemCluster(
        label="Capacity Test",
        uiCaseItems=[
            UICaseItem(cases=generate_normal_cases(CaseType.CapacityDim960)),
            UICaseItem(cases=generate_normal_cases(CaseType.CapacityDim128)),
        ],
    ),
    UICaseItemCluster(
        label="Streaming Test",
        uiCaseItems=[
            UICaseItem(
                label="Customize Streaming Test",
                description=(
                    "This case test the search performance during insertion. "
                    "VDBB will send insert requests to VectorDB at a fixed rate and "
                    "conduct a search test once the insert count reaches the search_stages. "
                    "After all data is inserted, optimization and search tests can be "
                    "optionally performed."
                ),
                cases=[generate_custom_streaming_case()],
                extra_custom_case_config_inputs=custom_streaming_config,
            )
        ],
    ),
    UICaseItemCluster(
        label="Full-Text Search (FTS) Test",
        uiCaseItems=get_fts_case_items(),
    ),
]

# DIVIDER = "DIVIDER"
DISPLAY_CASE_ORDER: list[CaseType] = [
    CaseType.Performance768D100M,
    CaseType.Performance768D10M,
    CaseType.Performance768D1M,
    CaseType.Performance1536D5M,
    CaseType.Performance1536D500K,
    CaseType.Performance1536D50K,
    CaseType.Performance1024D1M,
    CaseType.Performance1024D10M,
    CaseType.CapacityDim960,
    CaseType.CapacityDim128,
    CaseType.FTSBm25Performance,
]
CASE_NAME_ORDER = [case.case_cls().name for case in DISPLAY_CASE_ORDER]

# CASE_LIST = [
#     item for item in CASE_LIST_WITH_DIVIDER if isinstance(item, CaseType)]


class CaseConfigInput(BaseModel):
    label: CaseConfigParamType
    inputType: InputType = InputType.Text
    inputConfig: dict = {}
    inputHelp: str = ""
    displayLabel: str = ""
    # todo type should be a function
    isDisplayed: typing.Any = lambda config: True


CaseConfigParamInput_IndexType = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.HNSW_SQ.value,
            IndexType.HNSW_PQ.value,
            IndexType.HNSW_PRQ.value,
            IndexType.IVFFlat.value,
            IndexType.IVFPQ.value,
            IndexType.IVFSQ8.value,
            IndexType.IVF_RABITQ.value,
            IndexType.SCANN_MILVUS.value,
            IndexType.DISKANN.value,
            IndexType.Flat.value,
            IndexType.AUTOINDEX.value,
            IndexType.GPU_IVF_FLAT.value,
            IndexType.GPU_IVF_PQ.value,
            IndexType.GPU_CAGRA.value,
            IndexType.GPU_BRUTE_FORCE.value,
        ],
    },
)

CaseConfigParamInput_IndexType_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputType=InputType.Option,
    inputHelp="Select OceanBase index type",
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.HNSW_SQ.value,
            IndexType.HNSW_BQ.value,
            IndexType.IVFFlat.value,
            IndexType.IVFSQ8.value,
            IndexType.IVFPQ.value,
        ],
    },
)

CaseConfigParamInput_IndexType_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.DISKANN.value,
        ],
    },
)

CaseConfigParamInput_IndexType_PgVectorScale = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.STREAMING_DISKANN.value,
        ],
    },
)


CaseConfigParamInput_storage_layout = CaseConfigInput(
    label=CaseConfigParamType.storage_layout,
    inputHelp="Select Storage Layout",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            "memory_optimized",
            "plain",
        ],
    },
)

CaseConfigParamInput_reranking_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.reranking,
    inputType=InputType.Bool,
    displayLabel="Enable Reranking",
    inputHelp="Enable if you want to use reranking while performing \
        similarity search with PQ",
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_quantized_fetch_limit_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.quantized_fetch_limit,
    displayLabel="Quantized Fetch Limit",
    inputHelp="Limit top-k vectors using the quantized vector comparison",
    inputType=InputType.Number,
    inputConfig={
        "min": 20,
        "max": 1000,
        "value": 200,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.reranking, False),
)

CaseConfigParamInput_pq_param_num_chunks_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.pq_param_num_chunks,
    displayLabel="pq_param_num_chunks",
    inputHelp="Number of chunks for product quantization (Defaults to 0). 0 means it is determined automatically, based on embedding dimensions.",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1028,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.reranking, False),
)


CaseConfigParamInput_reranking_metric_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.reranking_metric,
    displayLabel="Reranking Metric",
    inputType=InputType.Option,
    inputConfig={
        "options": [metric.value for metric in MetricType if metric.value not in ["HAMMING", "JACCARD", "DP", "BM25"]],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.reranking, False),
)


CaseConfigParamInput_max_neighbors_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.max_neighbors,
    displayLabel="max_neighbors",
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 300,
        "value": 32,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.DISKANN.value,
)

CaseConfigParamInput_l_value_ib = CaseConfigInput(
    label=CaseConfigParamType.l_value_ib,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 300,
        "value": 50,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.DISKANN.value,
)

CaseConfigParamInput_l_value_is = CaseConfigInput(
    label=CaseConfigParamType.l_value_is,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 300,
        "value": 40,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.DISKANN.value,
)

CaseConfigParamInput_maintenance_work_mem_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.maintenance_work_mem,
    inputHelp="Memory to use during index builds. Not to exceed the available free memory."
    "Specify in gigabytes. e.g. 8GB",
    inputType=InputType.Text,
    inputConfig={
        "value": "8GB",
    },
)

CaseConfigParamInput_max_parallel_workers_PgDiskANN = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: max_parallel_maintenance_workers,"
    " max_parallel_workers & table(parallel_workers)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 16,
    },
)

CaseConfigParamInput_num_neighbors = CaseConfigInput(
    label=CaseConfigParamType.num_neighbors,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 300,
        "value": 50,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)

CaseConfigParamInput_search_list_size = CaseConfigInput(
    label=CaseConfigParamType.search_list_size,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 300,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)

CaseConfigParamInput_max_alpha = CaseConfigInput(
    label=CaseConfigParamType.max_alpha,
    inputType=InputType.Float,
    inputConfig={
        "min": 0.1,
        "max": 2.0,
        "value": 1.2,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)

CaseConfigParamInput_num_dimensions = CaseConfigInput(
    label=CaseConfigParamType.num_dimensions,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 2000,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)

CaseConfigParamInput_query_search_list_size = CaseConfigInput(
    label=CaseConfigParamType.query_search_list_size,
    inputType=InputType.Number,
    inputConfig={
        "min": 50,
        "max": 150,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)


CaseConfigParamInput_query_rescore = CaseConfigInput(
    label=CaseConfigParamType.query_rescore,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 150,
        "value": 50,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.STREAMING_DISKANN.value,
)

CaseConfigParamInput_IndexType_PgVector = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.IVFFlat.value,
        ],
    },
)

CaseConfigParamInput_IndexType_PgVectoRS = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.IVFFlat.value,
            IndexType.Flat.value,
        ],
    },
)

CaseConfigParamInput_M = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.HNSW.value,
        IndexType.HNSW_SQ.value,
        IndexType.HNSW_PQ.value,
        IndexType.HNSW_PRQ.value,
    ],
)


CaseConfigParamInput_m = CaseConfigInput(
    label=CaseConfigParamType.m,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_m_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.m,
    displayLabel="m",
    inputHelp="HNSW graph degree (m) for OceanBase HNSW/HNSW_SQ/HNSW_BQ",
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 128,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW.value, IndexType.HNSW_SQ.value, IndexType.HNSW_BQ.value],
)


CaseConfigParamInput_EFConstruction_Milvus = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 256,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType]
    in [
        IndexType.HNSW.value,
        IndexType.HNSW_SQ.value,
        IndexType.HNSW_PQ.value,
        IndexType.HNSW_PRQ.value,
    ],
)

CaseConfigParamInput_EFConstruction_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    displayLabel="efConstruction",
    inputHelp="HNSW efConstruction for OceanBase HNSW/HNSW_SQ/HNSW_BQ",
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 65535,
        "value": 256,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW.value, IndexType.HNSW_SQ.value, IndexType.HNSW_BQ.value],
)

CaseConfigParamInput_SQType = CaseConfigInput(
    label=CaseConfigParamType.sq_type,
    inputType=InputType.Option,
    inputHelp="Scalar quantizer type.",
    inputConfig={
        "options": [SQType.SQ6.value, SQType.SQ8.value, SQType.BF16.value, SQType.FP16.value, SQType.FP32.value]
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.HNSW_SQ.value],
)

CaseConfigParamInput_Refine = CaseConfigInput(
    label=CaseConfigParamType.refine,
    inputType=InputType.Option,
    inputHelp="Whether refined data is reserved during index building.",
    inputConfig={"options": [True, False]},
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW_SQ.value, IndexType.HNSW_PQ.value, IndexType.HNSW_PRQ.value, IndexType.IVF_RABITQ.value],
)

CaseConfigParamInput_RefineType = CaseConfigInput(
    label=CaseConfigParamType.refine_type,
    inputType=InputType.Option,
    inputHelp="The data type of the refine index.",
    inputConfig={
        "options": [SQType.FP32.value, SQType.FP16.value, SQType.BF16.value, SQType.SQ8.value, SQType.SQ6.value]
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW_SQ.value, IndexType.HNSW_PQ.value, IndexType.HNSW_PRQ.value, IndexType.IVF_RABITQ.value]
    and config.get(CaseConfigParamType.refine, True),
)

CaseConfigParamInput_RefineK = CaseConfigInput(
    label=CaseConfigParamType.refine_k,
    inputType=InputType.Float,
    inputHelp="The magnification factor of refine compared to k.",
    inputConfig={"min": 1.0, "max": 10000.0, "value": 1.0},
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW_SQ.value, IndexType.HNSW_PQ.value, IndexType.HNSW_PRQ.value, IndexType.IVF_RABITQ.value]
    and config.get(CaseConfigParamType.refine, True),
)

CaseConfigParamInput_RBQBitsQuery = CaseConfigInput(
    label=CaseConfigParamType.rbq_bits_query,
    inputType=InputType.Number,
    inputHelp="The magnification factor of refine compared to k.",
    inputConfig={"min": 0, "max": 8, "value": 0},
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.IVF_RABITQ.value],
)

CaseConfigParamInput_EFConstruction_Weaviate = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 128,
    },
)

CaseConfigParamInput_EFConstruction_ES = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 128,
    },
)

CaseConfigParamInput_EFConstruction_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    displayLabel="EF Construction",
    inputType=InputType.Number,
    inputConfig={
        "min": 100,
        "max": 1024,
        "value": 256,
    },
)

CaseConfigParamInput_M_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.M,
    displayLabel="M",
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
)

CaseConfigParamInput_EF_SEARCH_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    displayLabel="EF Search",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1024,
        "value": 256,
    },
)

CaseConfigParamInput_EF_SEARCH_AliyunOpensearch = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000000,
        "value": 40,
    },
)


CaseConfigParamInput_maintenance_work_mem_PgVector = CaseConfigInput(
    label=CaseConfigParamType.maintenance_work_mem,
    inputHelp="Recommended value: 1.33x the index size, not to exceed the available free memory."
    "Specify in gigabytes. e.g. 8GB",
    inputType=InputType.Text,
    inputConfig={
        "value": "8GB",
    },
)

CaseConfigParamInput_max_parallel_workers_PgVector = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: max_parallel_maintenance_workers,"
    " max_parallel_workers & table(parallel_workers)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 16,
    },
)


CaseConfigParamInput_EFConstruction_PgVectoRS = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 2000,
        "value": 300,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_EFSearch_PgVectoRS = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65535,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_ef_search_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    displayLabel="ef_search",
    inputHelp="HNSW ef_search (session var ob_hnsw_ef_search) for OceanBase",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65535,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.HNSW.value, IndexType.HNSW_SQ.value, IndexType.HNSW_BQ.value],
)

CaseConfigParamInput_sample_per_nlist_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.sample_per_nlist,
    displayLabel="sample_per_nlist",
    inputHelp="OceanBase IVF training sample multiplier (total samples = sample_per_nlist * nlist)",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000000,
        "value": 256,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.IVFFlat.value, IndexType.IVFSQ8.value, IndexType.IVFPQ.value],
)

CaseConfigParamInput_ivf_nprobes_OceanBase = CaseConfigInput(
    label=CaseConfigParamType.ivf_nprobes,
    displayLabel="ivf_nprobes",
    inputHelp="OceanBase IVF search probes (session var ob_ivf_nprobes)",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65535,
        "value": 10,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.IVFFlat.value, IndexType.IVFSQ8.value, IndexType.IVFPQ.value],
)

CaseConfigParamInput_EFConstruction_PgVector = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 1024,
        "value": 256,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value,
)

CaseConfigParamInput_IndexType_ES = CaseConfigInput(
    label=CaseConfigParamType.index,
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.ES_HNSW.value,
            IndexType.ES_HNSW_INT8.value,
            IndexType.ES_HNSW_INT4.value,
            IndexType.ES_HNSW_BBQ.value,
        ],
    },
)

CaseConfigParamInput_NumShards_ES = CaseConfigInput(
    label=CaseConfigParamType.number_of_shards,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 128,
        "value": 1,
    },
)

CaseConfigParamInput_NumReplica_ES = CaseConfigInput(
    label=CaseConfigParamType.number_of_replicas,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 10,
        "value": 0,
    },
)

CaseConfigParamInput_RefreshInterval_ES = CaseConfigInput(
    label=CaseConfigParamType.refresh_interval,
    inputType=InputType.Text,
    inputConfig={"value": "30s"},
)

CaseConfigParamInput_UseRescore_ES = CaseConfigInput(
    label=CaseConfigParamType.use_rescore,
    inputType=InputType.Bool,
    inputConfig={"value": False},
    isDisplayed=lambda config: config.get(CaseConfigParamType.index, None) != IndexType.ES_HNSW.value,
    inputHelp="Recalculating scores using the original (non-quantized) vectors.",
)

CaseConfigParamInput_OversampleRatio_ES = CaseConfigInput(
    label=CaseConfigParamType.oversample_ratio,
    inputType=InputType.Float,
    inputConfig={"min": 1.0, "max": 100.0, "value": 2.0},
    isDisplayed=lambda config: config.get(CaseConfigParamType.use_rescore, False),
    inputHelp="Retrieving more candidates per shard for rescoring.",
)

CaseConfigParamInput_UseRouting_ES = CaseConfigInput(
    label=CaseConfigParamType.use_routing,
    inputType=InputType.Bool,
    inputConfig={"value": False},
    inputHelp="Using routing to improve label-filter case performance",
)


CaseConfigParamInput_M_ES = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
)


CaseConfigParamInput_NumCandidates_ES = CaseConfigInput(
    label=CaseConfigParamType.numCandidates,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 100,
    },
)

CaseConfigParamInput_EF_Milvus = CaseConfigInput(
    label=CaseConfigParamType.EF,
    inputType=InputType.Number,
    inputConfig={
        "min": 100,
        "max": MAX_STREAMLIT_INT,
        "value": 100,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType]
    in [
        IndexType.HNSW.value,
        IndexType.HNSW_SQ.value,
        IndexType.HNSW_PQ.value,
        IndexType.HNSW_PRQ.value,
    ],
)

CaseConfigParamInput_EF_Weaviate = CaseConfigInput(
    label=CaseConfigParamType.EF,
    inputType=InputType.Number,
    inputConfig={
        "min": -1,
        "max": MAX_STREAMLIT_INT,
        "value": -1,
    },
)

CaseConfigParamInput_MaxConnections = CaseConfigInput(
    label=CaseConfigParamType.MaxConnections,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 64},
)

CaseConfigParamInput_SearchList = CaseConfigInput(
    label=CaseConfigParamType.SearchList,
    inputType=InputType.Number,
    inputConfig={
        "min": 100,
        "max": MAX_STREAMLIT_INT,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.DISKANN.value,
)

CaseConfigParamInput_Nlist = CaseConfigInput(
    label=CaseConfigParamType.Nlist,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 1024,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.IVFFlat.value,
        IndexType.IVFPQ.value,
        IndexType.IVFSQ8.value,
        IndexType.IVF_RABITQ.value,
        IndexType.SCANN_MILVUS.value,
        IndexType.GPU_IVF_FLAT.value,
        IndexType.GPU_IVF_PQ.value,
        IndexType.GPU_BRUTE_FORCE.value,
    ],
)

CaseConfigParamInput_with_raw_data = CaseConfigInput(
    label=CaseConfigParamType.with_raw_data,
    inputType=InputType.Option,
    inputHelp="Whether to include raw data in the index. Setting to True enables reordering with original vectors.",
    inputConfig={"options": [False, True]},
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.SCANN_MILVUS.value,
)

CaseConfigParamInput_reorder_k = CaseConfigInput(
    label=CaseConfigParamType.reorder_k,
    inputType=InputType.Number,
    inputHelp="Number of candidate vectors to reorder. Must be greater than or equal to k.",
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.SCANN_MILVUS.value,
)

CaseConfigParamInput_Nprobe = CaseConfigInput(
    label=CaseConfigParamType.Nprobe,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 64,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.IVFFlat.value,
        IndexType.IVFPQ.value,
        IndexType.IVFSQ8.value,
        IndexType.IVF_RABITQ.value,
        IndexType.SCANN_MILVUS.value,
        IndexType.GPU_IVF_FLAT.value,
        IndexType.GPU_IVF_PQ.value,
        IndexType.GPU_BRUTE_FORCE.value,
    ],
)

CaseConfigParamInput_M_PQ = CaseConfigInput(
    label=CaseConfigParamType.m,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 32,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.GPU_IVF_PQ.value, IndexType.HNSW_PQ.value, IndexType.HNSW_PRQ.value, IndexType.IVFPQ.value],
)


CaseConfigParamInput_Nbits_PQ = CaseConfigInput(
    label=CaseConfigParamType.nbits,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 8,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [IndexType.GPU_IVF_PQ.value, IndexType.HNSW_PQ.value, IndexType.HNSW_PRQ.value, IndexType.IVFPQ.value],
)

CaseConfigParamInput_NRQ = CaseConfigInput(
    label=CaseConfigParamType.nrq,
    inputType=InputType.Number,
    inputHelp="The number of residual subquantizers.",
    inputConfig={
        "min": 1,
        "max": 16,
        "value": 2,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.HNSW_PRQ.value],
)

CaseConfigParamInput_intermediate_graph_degree = CaseConfigInput(
    label=CaseConfigParamType.intermediate_graph_degree,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 64,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_graph_degree = CaseConfigInput(
    label=CaseConfigParamType.graph_degree,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 32,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_itopk_size = CaseConfigInput(
    label=CaseConfigParamType.itopk_size,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 128,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_team_size = CaseConfigInput(
    label=CaseConfigParamType.team_size,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 65536,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_search_width = CaseConfigInput(
    label=CaseConfigParamType.search_width,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 65536,
        "value": 4,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_min_iterations = CaseConfigInput(
    label=CaseConfigParamType.min_iterations,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 65536,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_max_iterations = CaseConfigInput(
    label=CaseConfigParamType.max_iterations,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 65536,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)

CaseConfigParamInput_build_algo = CaseConfigInput(
    label=CaseConfigParamType.build_algo,
    inputType=InputType.Option,
    inputConfig={
        "options": ["IVF_PQ", "NN_DESCENT"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.GPU_CAGRA.value],
)


CaseConfigParamInput_cache_dataset_on_device = CaseConfigInput(
    label=CaseConfigParamType.cache_dataset_on_device,
    inputType=InputType.Option,
    inputConfig={
        "options": ["false", "true"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.GPU_CAGRA.value,
        IndexType.GPU_IVF_PQ.value,
        IndexType.GPU_IVF_FLAT.value,
        IndexType.GPU_BRUTE_FORCE.value,
    ],
)

CaseConfigParamInput_refine_ratio = CaseConfigInput(
    label=CaseConfigParamType.refine_ratio,
    inputType=InputType.Number,
    inputConfig={
        "min": 1.0,
        "max": 2.0,
        "value": 1.0,
        "step": 0.01,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.GPU_CAGRA.value,
        IndexType.GPU_IVF_PQ.value,
        IndexType.GPU_IVF_FLAT.value,
        IndexType.GPU_BRUTE_FORCE.value,
    ],
)

CaseConfigParamInput_Lists = CaseConfigInput(
    label=CaseConfigParamType.lists,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 10,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in [IndexType.IVFFlat.value],
)

CaseConfigParamInput_Probes = CaseConfigInput(
    label=CaseConfigParamType.probes,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 1,
    },
)

CaseConfigParamInput_Lists_PgVector = CaseConfigInput(
    label=CaseConfigParamType.lists,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 10,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.IVFFlat.value,
)

CaseConfigParamInput_Probes_PgVector = CaseConfigInput(
    label=CaseConfigParamType.probes,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65536,
        "value": 1,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.IVFFlat.value,
)

CaseConfigParamInput_EFSearch_PgVector = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 2048,
        "value": 256,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)


CaseConfigParamInput_QuantizationType_PgVectoRS = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["trivial", "scalar", "product"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.HNSW.value,
        IndexType.IVFFlat.value,
    ],
)

CaseConfigParamInput_QuantizationType_PgVector = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "bit", "halfvec"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.HNSW.value,
        IndexType.IVFFlat.value,
    ],
)

CaseConfigParamInput_QuantizationRatio_PgVectoRS = CaseConfigInput(
    label=CaseConfigParamType.quantizationRatio,
    inputType=InputType.Option,
    inputConfig={
        "options": ["x4", "x8", "x16", "x32", "x64"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.quantizationType, None) == "product"
    and config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.HNSW.value,
        IndexType.IVFFlat.value,
    ],
)

CaseConfigParamInput_TableQuantizationType_PgVector = CaseConfigInput(
    label=CaseConfigParamType.tableQuantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "bit", "halfvec"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None)
    in [
        IndexType.HNSW.value,
        IndexType.IVFFlat.value,
    ],
)

CaseConfigParamInput_max_parallel_workers_PgVectorRS = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: [optimizing.optimizing_threads]",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 16,
    },
)

CaseConfigParamInput_ZillizLevel = CaseConfigInput(
    label=CaseConfigParamType.level,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10,
        "value": 1,
    },
)

CaseConfigParamInput_reranking_PgVector = CaseConfigInput(
    label=CaseConfigParamType.reranking,
    inputType=InputType.Bool,
    displayLabel="Enable Reranking",
    inputHelp="Enable if you want to use reranking while performing \
        similarity search in binary quantization",
    inputConfig={
        "value": False,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.quantizationType, None) == "bit",
)

CaseConfigParamInput_quantized_fetch_limit_PgVector = CaseConfigInput(
    label=CaseConfigParamType.quantizedFetchLimit,
    displayLabel="Quantized vector fetch limit",
    inputHelp="Limit top-k vectors using the quantized vector comparison --bound by ef_search",
    inputType=InputType.Number,
    inputConfig={
        "min": 20,
        "max": 1000,
        "value": 200,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.quantizationType, None) == "bit"
    and config.get(CaseConfigParamType.reranking, False),
)


CaseConfigParamInput_reranking_metric_PgVector = CaseConfigInput(
    label=CaseConfigParamType.rerankingMetric,
    inputType=InputType.Option,
    inputConfig={
        "options": [metric.value for metric in MetricType if metric.value not in ["HAMMING", "JACCARD", "BM25"]],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.quantizationType, None) == "bit"
    and config.get(CaseConfigParamType.reranking, False),
)


# PolarDB for PostgreSQL HNSW configs
CaseConfigParamInput_IndexType_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="PolarDB for PostgreSQL currently supports the HNSW index in VectorDBBench",
    inputType=InputType.Option,
    inputConfig={"options": [IndexType.HNSW.value]},
)

CaseConfigParamInput_HnswQuantization_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.hnsw_quantization,
    displayLabel="Internal quantization",
    inputHelp="PolarDB HNSW internal quantizer; None keeps the standard pgvector code format",
    inputType=InputType.Option,
    inputConfig={"options": [None, "pq", "sq4", "sq8", "rabitq"]},
)

CaseConfigParamInput_PostLoadIndex_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.post_load_index,
    displayLabel="Create index after load",
    inputHelp="Disable to build the HNSW index before loading data",
    inputType=InputType.Bool,
    inputConfig={"value": True},
)

CaseConfigParamInput_PQM_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.pq_m,
    displayLabel="PQ sub-quantizers",
    inputHelp="Number of sub-quantizers used by PQ",
    inputType=InputType.Number,
    inputConfig={
        "min": 2,
        "max": 4096,
        "value": 32,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.hnsw_quantization, None) == "pq",
)

CaseConfigParamInput_TrainSamples_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.train_samples,
    displayLabel="Quantizer train samples",
    inputHelp="Number of sampled rows used to train the internal quantizer",
    inputType=InputType.Number,
    inputConfig={
        "min": 100,
        "max": MAX_STREAMLIT_INT,
        "value": 1000,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.hnsw_quantization, None) is not None,
)

CaseConfigParamInput_QuantizationNbits_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.quantization_nbits,
    displayLabel="RaBitQ bits per dimension",
    inputHelp="RaBitQ code width",
    inputType=InputType.Option,
    inputConfig={"options": [1, 4, 8]},
    isDisplayed=lambda config: config.get(CaseConfigParamType.hnsw_quantization, None) == "rabitq",
)

CaseConfigParamInput_GraphCache_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.graph_cache,
    displayLabel="Enable Graph Cache",
    inputHelp="Build Graph Cache and wait until it is usable before search",
    inputType=InputType.Bool,
    inputConfig={"value": True},
)

CaseConfigParamInput_GraphCacheTimeout_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.graph_cache_timeout,
    displayLabel="Graph Cache timeout (seconds)",
    inputHelp="Maximum time to wait for Graph Cache to become usable",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": MAX_STREAMLIT_INT,
        "value": DEFAULT_GRAPH_CACHE_TIMEOUT_SECONDS,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.graph_cache, True),
)

CaseConfigParamInput_IterativeScan_PolarDBPG = CaseConfigInput(
    label=CaseConfigParamType.iterative_scan,
    displayLabel="Iterative scan",
    inputHelp="Graph Cache requires iterative scan to remain off",
    inputType=InputType.Option,
    inputConfig={"options": ["off", "strict_order", "relaxed_order"]},
    isDisplayed=lambda config: not config.get(CaseConfigParamType.graph_cache, True),
)

CaseConfigParamInput_IndexType_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.PGSVS_VAMANA.value,
        ],
    },
)

CaseConfigParamInput_graph_degree_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.graph_degree,
    displayLabel="Graph degree",
    inputHelp="Maximum number of neighbors per graph node (reloption graph_degree)",
    inputType=InputType.Number,
    inputConfig={
        "min": 16,
        "max": 256,
        "value": 32,
    },
)

CaseConfigParamInput_alpha_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.alpha,
    displayLabel="Alpha",
    inputHelp="Pruning alpha, encoded as alpha*100 (e.g. 120 = alpha 1.2). -1 uses the SVS library default.",
    inputType=InputType.Number,
    inputConfig={
        "min": -1,
        "max": 200,
        "value": -1,
    },
)

CaseConfigParamInput_build_window_size_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.build_window_size,
    displayLabel="Build window size",
    inputHelp="Search window size used while building the graph. -1 uses 2 * graph_degree.",
    inputType=InputType.Number,
    inputConfig={
        "min": -1,
        "max": 1000,
        "value": -1,
    },
)

CaseConfigParamInput_compression_type_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.compression_type,
    displayLabel="Compression type",
    inputHelp="0 = none, 1 = LeanVec, 2 = LVQ",
    inputType=InputType.Option,
    inputConfig={
        "options": [0, 1, 2],
    },
)

CaseConfigParamInput_compression_primary_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.compression_primary,
    displayLabel="Compression primary bits",
    inputHelp="Primary encoding width for LeanVec/LVQ compression",
    inputType=InputType.Option,
    inputConfig={
        # 4 first: valid with every secondary option below, for both LeanVec and LVQ.
        "options": [4, 8, -4, -8],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.compression_type, 0) in [1, 2],
)

CaseConfigParamInput_compression_secondary_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.compression_secondary,
    displayLabel="Compression secondary bits",
    inputHelp="Secondary/residual encoding width. 0 (no residual) is only valid when compression type is LVQ.",
    inputType=InputType.Option,
    inputConfig={
        # 8 first: valid with the default primary=4, for both LeanVec and LVQ.
        "options": [8, 4, 0, -4, -8],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.compression_type, 0) in [1, 2],
)

CaseConfigParamInput_leanvec_dims_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.leanvec_dims,
    displayLabel="LeanVec dimensions",
    inputHelp="Reduced dimensionality for LeanVec compression. -1 uses dimensions/2.",
    inputType=InputType.Number,
    inputConfig={
        "min": -1,
        "max": 2000,
        "value": -1,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.compression_type, 0) == 1,
)

CaseConfigParamInput_normalize_cosine_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.normalize_cosine,
    displayLabel="Normalize for cosine",
    inputType=InputType.Bool,
    inputHelp="Normalize vectors and build an L2 index instead of relying on a cosine operator class",
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_quantization_type_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "halfvec"],
    },
)

CaseConfigParamInput_table_quantization_type_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.tableQuantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "halfvec"],
    },
)

CaseConfigParamInput_use_search_history_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.use_search_history,
    displayLabel="Use search history",
    inputType=InputType.Bool,
    inputHelp="Reuse visited-node history across searches; also set as the default at index build time",
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_search_window_size_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.search_window_size,
    displayLabel="Search window size",
    inputHelp="svs.search_window_size -- search beam width; higher improves recall at the cost of latency",
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 10000,
        "value": 100,
    },
)

CaseConfigParamInput_maintenance_work_mem_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.maintenance_work_mem,
    inputHelp="Recommended value: 1.33x the index size, not to exceed the available free memory."
    "Specify in gigabytes. e.g. 8GB",
    inputType=InputType.Text,
    inputConfig={
        "value": "8GB",
    },
)

CaseConfigParamInput_max_parallel_workers_PgSVS = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: max_parallel_maintenance_workers,"
    " max_parallel_workers & table(parallel_workers)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 16,
    },
)


CaseConfigParamInput_IndexType_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.SCANN.value,
        ],
    },
)

CaseConfigParamInput_num_leaves_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.numLeaves,
    displayLabel="Num Leaves",
    inputHelp="The number of partition to apply to this index",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1048576,
        "value": 200,
    },
)

CaseConfigParamInput_quantizer_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.quantizer,
    inputType=InputType.Option,
    inputConfig={
        "options": ["SQ8", "Flat"],
    },
)

CaseConfigParamInput_max_num_levels_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.maxNumLevels,
    inputType=InputType.Option,
    inputConfig={
        "options": [1, 2],
    },
)

CaseConfigParamInput_enable_pca_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.enablePca,
    inputType=InputType.Option,
    inputConfig={
        "options": ["on", "off"],
    },
)

CaseConfigParamInput_num_leaves_to_search_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.numLeavesToSearch,
    displayLabel="Num leaves to search",
    inputHelp="The database flag controls the trade off between recall and QPS",
    inputType=InputType.Number,
    inputConfig={
        "min": 20,
        "max": 10486,
        "value": 20,
    },
)

CaseConfigParamInput_max_top_neighbors_buffer_size_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.maxTopNeighborsBufferSize,
    displayLabel="Max top neighbors buffer size",
    inputHelp="The database flag specifies the size of cache used to improve the \
        performance for filtered queries by scoring or ranking the scanned candidate \
        neighbors in memory instead of the disk",
    inputType=InputType.Number,
    inputConfig={
        "min": 10000,
        "max": 60000,
        "value": 20000,
    },
)

CaseConfigParamInput_pre_reordering_num_neighbors_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.preReorderingNumNeigbors,
    displayLabel="Pre reordering num neighbors",
    inputHelp="Specifies the number of candidate neighbors to consider during the reordering \
        stages after initial search identifies a set of candidates",
    inputType=InputType.Number,
    inputConfig={
        "min": 20,
        "max": 10486,
        "value": 80,
    },
)

CaseConfigParamInput_num_search_threads_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.numSearchThreads,
    displayLabel="Num of searcher threads",
    inputHelp="The number of searcher threads for multi-thread search.",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100,
        "value": 2,
    },
)

CaseConfigParamInput_max_num_prefetch_datasets_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.maxNumPrefetchDatasets,
    displayLabel="Max num prefetch datasets",
    inputHelp="The maximum number of data batches to prefetch during index search, where batch is a group of buffer pages",
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 150,
        "value": 100,
    },
)

CaseConfigParamInput_maintenance_work_mem_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.maintenance_work_mem,
    inputHelp="Recommended value: 1.33x the index size, not to exceed the available free memory."
    "Specify in gigabytes. e.g. 8GB",
    inputType=InputType.Text,
    inputConfig={
        "value": "8GB",
    },
)

CaseConfigParamInput_max_parallel_workers_AlloyDB = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: max_parallel_maintenance_workers,"
    " max_parallel_workers & table(parallel_workers)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 7,
    },
)

CaseConfigParamInput_IndexType_LakebaseVector = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.LAKEBASE_ANN.value,
        ],
    },
)

CaseConfigParamInput_max_parallel_workers_LakebaseVector = CaseConfigInput(
    label=CaseConfigParamType.max_parallel_workers,
    displayLabel="Max parallel workers",
    inputHelp="Recommended value: (cpu cores - 1). This will set the parameters: max_parallel_maintenance_workers,"
    " max_parallel_workers & table(parallel_workers)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1024,
        "value": 16,
    },
)

CaseConfigParamInput_Probes_LakebaseVector = CaseConfigInput(
    label=CaseConfigParamType.probes,
    displayLabel="Probes",
    inputHelp=(
        "Optional positive integer or comma-separated positive integers for lakebase_ann.probes "
        "(for example: 10 or 54,380); leave empty to use the server default"
    ),
    inputType=InputType.Text,
    inputConfig={
        "value": "",
    },
)

CaseConfigParamInput_Epsilon_LakebaseVector = CaseConfigInput(
    label=CaseConfigParamType.epsilon,
    displayLabel="Epsilon",
    inputHelp="Optional lakebase_ann reranking margin; leave empty to use the server default",
    inputType=InputType.Float,
    inputConfig={
        "min": 0.0,
        "max": 4.0,
        "step": 0.1,
        "value": None,
    },
)

CaseConfigParamInput_EFConstruction_AliES = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 360,
    },
)

CaseConfigParamInput_M_AliES = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 30,
    },
)
CaseConfigParamInput_NumCandidates_AliES = CaseConfigInput(
    label=CaseConfigParamType.numCandidates,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 100,
    },
)

CaseConfigParamInput_IndexType_TES = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="hnsw or vsearch",
    inputType=InputType.Text,
    inputConfig={
        "value": "hnsw",
    },
)

CaseConfigParamInput_EFConstruction_TES = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 360,
    },
)

CaseConfigParamInput_M_TES = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 30,
    },
)
CaseConfigParamInput_NumCandidates_TES = CaseConfigInput(
    label=CaseConfigParamType.numCandidates,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 100,
    },
)

# CockroachDB configs
CaseConfigParamInput_IndexType_CockroachDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type (all use C-SPANN vector index)",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.Flat.value,
            IndexType.HNSW.value,
            IndexType.IVFFlat.value,
        ],
    },
)

CaseConfigParamInput_MinPartitionSize_CockroachDB = CaseConfigInput(
    label=CaseConfigParamType.min_partition_size,
    inputHelp="Minimum partition size (1-1024)",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1024,
        "value": 16,
    },
)

CaseConfigParamInput_MaxPartitionSize_CockroachDB = CaseConfigInput(
    label=CaseConfigParamType.max_partition_size,
    inputHelp="Maximum partition size",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 128,
    },
)

CaseConfigParamInput_BuildBeamSize_CockroachDB = CaseConfigInput(
    label=CaseConfigParamType.build_beam_size,
    inputHelp="Build beam size for index creation",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100,
        "value": 8,
    },
)

CaseConfigParamInput_VectorSearchBeamSize_CockroachDB = CaseConfigInput(
    label=CaseConfigParamType.vector_search_beam_size,
    inputHelp="Vector search beam size",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 32,
    },
)

CaseConfigParamInput_IndexType_MariaDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
        ],
    },
)

CaseConfigParamInput_StorageEngine_MariaDB = CaseConfigInput(
    label=CaseConfigParamType.storage_engine,
    inputHelp="Select Storage Engine",
    inputType=InputType.Option,
    inputConfig={
        "options": ["InnoDB", "MyISAM"],
    },
)

CaseConfigParamInput_M_AliSQL = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputHelp="M parameter in HNSW vector indexing",
    inputType=InputType.Number,
    inputConfig={
        "min": 3,
        "max": 200,
        "value": 6,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_EFSearch_AliSQL = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputHelp="vidx_hnsw_ef_search",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 20,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_IndexType_AliSQL = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
        ],
    },
)

CaseConfigParamInput_M_MariaDB = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputHelp="M parameter in MHNSW vector indexing",
    inputType=InputType.Number,
    inputConfig={
        "min": 3,
        "max": 200,
        "value": 6,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_EFSearch_MariaDB = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputHelp="mhnsw_ef_search",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 20,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_CacheSize_MariaDB = CaseConfigInput(
    label=CaseConfigParamType.max_cache_size,
    inputHelp="mhnsw_max_cache_size",
    inputType=InputType.Number,
    inputConfig={
        "min": 1048576,
        "max": (1 << 53) - 1,
        "value": 16 * 1024**3,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)
CaseConfigParamInput_Milvus_use_partition_key = CaseConfigInput(
    label=CaseConfigParamType.use_partition_key,
    inputType=InputType.Option,
    inputHelp="whether to use partition_key for label-filter cases. only works in label-filter cases",
    inputConfig={"options": [False, True]},
)

CaseConfigParamInput_Milvus_force_merge_enabled = CaseConfigInput(
    label=CaseConfigParamType.force_merge_enabled,
    displayLabel="Force Merge Enabled",
    inputHelp=(
        "Force-merge compaction during optimize. Disable for a sooner ready-to-search "
        "state at the cost of segments not merged to their fullest potential."
    ),
    inputType=InputType.Bool,
    inputConfig={"value": True},
)

CaseConfigParamInput_Milvus_force_merge_target_size_mb = CaseConfigInput(
    label=CaseConfigParamType.force_merge_target_size_mb,
    displayLabel="Force Merge Target Size (MB)",
    inputHelp=(
        "Target merged segment size in MB requested for the force-merge compaction during "
        "optimize; the effective cap depends on the Milvus server. Leave empty to keep the "
        "current unbounded single-segment behavior; e.g. 1024 for bounded segments."
    ),
    inputType=InputType.Number,
    inputConfig={
        "value": None,
        "min": 1,
        "max": MAX_STREAMLIT_INT,
    },
)


CaseConfigParamInput_MongoDBQuantizationType = CaseConfigInput(
    label=CaseConfigParamType.mongodb_quantization_type,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "scalar", "binary"],
    },
)


CaseConfigParamInput_MongoDBNumCandidatesRatio = CaseConfigInput(
    label=CaseConfigParamType.mongodb_num_candidates_ratio,
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 20,
        "value": 10,
    },
)

CaseConfigParamInput_MongoDBExact = CaseConfigInput(
    label=CaseConfigParamType.mongodb_exact,
    inputType=InputType.Bool,
    displayLabel="Exact (ENN)",
    inputHelp="Atlas $vectorSearch exact nearest neighbor. Default False keeps ANN.",
    inputConfig={
        "value": False,
    },
)


CaseConfigParamInput_M_Vespa = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_IndexType_Vespa = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
        ],
    },
)

CaseConfigParamInput_QuantizationType_Vespa = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    inputType=InputType.Option,
    inputConfig={
        "options": ["none", "binary"],
    },
)

CaseConfigParamInput_EFConstruction_Vespa = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 512,
        "value": 200,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value,
)

CaseConfigParamInput_INDEX_THREAD_QTY_DURING_FORCE_MERGE_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.index_thread_qty_during_force_merge,
    displayLabel="Index Thread Qty During Force Merge",
    inputHelp="Thread count during force merge operations",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 32,
        "value": 4,
    },
)

CaseConfigParamInput_NUMBER_OF_INDEXING_CLIENTS_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.number_of_indexing_clients,
    displayLabel="Number of Indexing Clients",
    inputHelp="Number of concurrent clients for data insertion",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 32,
        "value": 1,
    },
)

CaseConfigParamInput_NUMBER_OF_SHARDS_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.number_of_shards,
    displayLabel="Number of Shards",
    inputHelp="Number of primary shards for the index",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 32,
        "value": 1,
    },
)

CaseConfigParamInput_NUMBER_OF_REPLICAS_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.number_of_replicas,
    displayLabel="Number of Replicas",
    inputHelp="Number of replica copies for each primary shard",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 10,
        "value": 1,
    },
)

CaseConfigParamInput_INDEX_THREAD_QTY_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.index_thread_qty,
    displayLabel="Index Thread Qty",
    inputHelp="Thread count for native engine indexing",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 32,
        "value": 4,
    },
)

CaseConfigParamInput_ENGINE_NAME_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.engine_name,
    displayLabel="Engine",
    inputHelp="HNSW algorithm implementation to use",
    inputType=InputType.Option,
    inputConfig={
        "options": ["faiss", "nmslib", "lucene"],
        "default": "faiss",
    },
)

CaseConfigParamInput_METRIC_TYPE_NAME_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.metric_type_name,
    displayLabel="Metric Type",
    inputHelp="Distance metric type for vector similarity",
    inputType=InputType.Option,
    inputConfig={
        "options": ["l2", "cosine", "ip"],
        "default": "l2",
    },
)

CaseConfigParamInput_REFRESH_INTERVAL_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.refresh_interval,
    displayLabel="Refresh Interval",
    inputHelp="How often to make new data searchable. (e.g., 30s, 1m).",
    inputType=InputType.Text,
    inputConfig={"value": "60s", "placeholder": "e.g. 30s, 1m"},
)

CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.replication_type,
    displayLabel="Replication Type",
    inputHelp="Replication strategy: DOCUMENT (default) or SEGMENT",
    inputType=InputType.Option,
    inputConfig={
        "options": ["DOCUMENT", "SEGMENT"],
        "default": "DOCUMENT",
    },
)

CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.knn_derived_source_enabled,
    displayLabel="KNN Derived Source Enabled",
    inputHelp="Enable KNN derived source (OpenSearch 3.x+ only). Ignored for 2.x versions.",
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_MEMORY_OPTIMIZED_SEARCH_AWSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.memory_optimized_search,
    displayLabel="Memory Optimized Search",
    inputHelp="Enable memory-optimized search (OpenSearch 3.1+ and FAISS engine only).",
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
    isDisplayed=lambda config: (config.get(CaseConfigParamType.engine_name, "").lower() == "faiss"),
)

CaseConfigParamInput_ON_DISK_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.on_disk,
    displayLabel="Disk-based Search",
    inputHelp="Enable disk-based storage with Binary Quantization",
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_COMPRESSION_LEVEL_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.compression_level,
    displayLabel="Compression Level",
    inputHelp="Binary quantization compression ratio for disk storage",
    inputType=InputType.Option,
    inputConfig={
        "options": ["32x", "16x", "8x", "4x", "2x", "1x"],
        "default": "32x",
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.on_disk, False) == True,
)

CaseConfigParamInput_OVERSAMPLE_FACTOR_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.oversample_factor,
    displayLabel="Oversample Factor",
    inputHelp="Rescoring oversample factor for two-phase search",
    inputType=InputType.Float,
    inputConfig={
        "min": 1.0,
        "max": 10.0,
        "value": 3.0,
        "step": 0.5,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.on_disk, False) == True,
)

CaseConfigParamInput_ENGINE_NAME_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.engine_name,
    displayLabel="Engine",
    inputHelp="HNSW algorithm implementation to use",
    inputType=InputType.Option,
    inputConfig={
        "options": ["faiss", "lucene"],
        "default": "faiss",
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.on_disk, False) == False,
)

CaseConfigParamInput_QUANTIZATION_TYPE_LUCENE_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    displayLabel="Quantization Type",
    inputHelp="Scalar quantization for Lucene engine",
    inputType=InputType.Option,
    inputConfig={
        "options": ["None", "LuceneSQ"],
        "default": "None",
    },
    isDisplayed=lambda config: (
        not config.get(CaseConfigParamType.on_disk, False) and config.get(CaseConfigParamType.engine_name) == "lucene"
    ),
)

CaseConfigParamInput_QUANTIZATION_TYPE_FAISS_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.quantizationType,
    displayLabel="Quantization Type",
    inputHelp="Scalar quantization for FAISS engine",
    inputType=InputType.Option,
    inputConfig={
        "options": ["None", "FaissSQfp16"],
        "default": "None",
    },
    isDisplayed=lambda config: (
        not config.get(CaseConfigParamType.on_disk, False) and config.get(CaseConfigParamType.engine_name) == "faiss"
    ),
)

CaseConfigParamInput_CONFIDENCE_INTERVAL_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.confidence_interval,
    displayLabel="Confidence Interval",
    inputHelp="Quantile range for Lucene SQ (0.9-1.0, 0 for dynamic, or empty for auto)",
    inputType=InputType.Float,
    inputConfig={
        "min": 0.0,
        "max": 1.0,
        "value": None,
        "step": 0.1,
    },
    isDisplayed=lambda config: (
        not config.get(CaseConfigParamType.on_disk, False)
        and config.get(CaseConfigParamType.quantizationType) == "LuceneSQ"
    ),
)

CaseConfigParamInput_CLIP_OSSOpensearch = CaseConfigInput(
    label=CaseConfigParamType.clip,
    displayLabel="Clip Vectors",
    inputHelp="Clip out-of-range values to [-65504, 65504] for FP16",
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
    isDisplayed=lambda config: (
        not config.get(CaseConfigParamType.on_disk, False)
        and config.get(CaseConfigParamType.quantizationType) == "FaissSQfp16"
    ),
)

CaseConfigParamInput_IndexType_FTS = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="FTS Index Type (currently only AUTOINDEX supported)",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.FTS.value,
        ],
    },
    isDisplayed=lambda config: False,  # Hidden since FTS only has one index type currently
)

CaseConfigParamInput_FTS_inverted_index_algo = CaseConfigInput(
    label=CaseConfigParamType.inverted_index_algo,
    displayLabel="Inverted Index Algorithm",
    inputHelp="Algorithm for building and querying sparse inverted index.",
    inputType=InputType.Option,
    inputConfig={
        "value": "DAAT_MAXSCORE",
        "options": ["DAAT_MAXSCORE", "DAAT_WAND", "TAAT_NAIVE"],
    },
)

CaseConfigParamInput_FTS_bm25_k1 = CaseConfigInput(
    label=CaseConfigParamType.bm25_k1,
    displayLabel="BM25 k1",
    inputHelp="BM25 k1 parameter controls term frequency saturation [1.2, 2.0]. Higher values emphasize term frequency.",
    inputType=InputType.Float,
    inputConfig={
        "value": 1.5,
        "step": 0.1,
        "min": 1.2,
        "max": 2.0,
    },
)

CaseConfigParamInput_FTS_bm25_b = CaseConfigInput(
    label=CaseConfigParamType.bm25_b,
    displayLabel="BM25 b",
    inputHelp="BM25 b parameter controls document length normalization [0.0, 1.0]. 0.75 is commonly used.",
    inputType=InputType.Float,
    inputConfig={
        "value": 0.75,
        "step": 0.05,
        "min": 0.0,
        "max": 1.0,
    },
)

CaseConfigParamInput_FTS_analyzer_tokenizer = CaseConfigInput(
    label=CaseConfigParamType.analyzer_tokenizer,
    displayLabel="Analyzer Tokenizer",
    inputHelp="Text tokenizer type for BM25 analysis.",
    inputType=InputType.Option,
    inputConfig={
        "value": "standard",
        "options": ["standard", "whitespace", "keyword"],
    },
)

CaseConfigParamInput_FTS_analyzer_enable_lowercase = CaseConfigInput(
    label=CaseConfigParamType.analyzer_enable_lowercase,
    displayLabel="Enable Lowercase Filter",
    inputHelp="Convert text to lowercase during analysis.",
    inputType=InputType.Bool,
    inputConfig={
        "value": True,
    },
)

CaseConfigParamInput_FTS_analyzer_max_token_length = CaseConfigInput(
    label=CaseConfigParamType.analyzer_max_token_length,
    displayLabel="Max Token Length",
    inputHelp="Maximum length of individual tokens (optional, leave empty to disable).",
    inputType=InputType.Number,
    inputConfig={
        "value": None,
        "min": 1,
        "max": 100,
    },
)

CaseConfigParamInput_FTS_analyzer_stop_words = CaseConfigInput(
    label=CaseConfigParamType.analyzer_stop_words,
    displayLabel="Stop Words",
    inputHelp="Comma-separated list of stop words to filter out.",
    inputType=InputType.Text,
    inputConfig={
        "value": "",
        "placeholder": "of,to,the,and,or",
    },
)

CaseConfigParamInput_FTS_drop_ratio_search = CaseConfigInput(
    label=CaseConfigParamType.drop_ratio_search,
    displayLabel="Drop Ratio (search)",
    inputHelp="Search-time sparsification ratio. 0.0 keeps best recall; larger is faster.",
    inputType=InputType.Float,
    inputConfig={
        "value": 0.0,
        "step": 0.1,
        "min": 0.0,
        "max": 0.99,
    },
)


MilvusLoadConfig = [
    CaseConfigParamInput_IndexType,
    CaseConfigParamInput_M,
    CaseConfigParamInput_EFConstruction_Milvus,
    CaseConfigParamInput_Nlist,
    CaseConfigParamInput_with_raw_data,
    CaseConfigParamInput_M_PQ,
    CaseConfigParamInput_Nbits_PQ,
    CaseConfigParamInput_intermediate_graph_degree,
    CaseConfigParamInput_graph_degree,
    CaseConfigParamInput_build_algo,
    CaseConfigParamInput_cache_dataset_on_device,
    CaseConfigParamInput_SQType,
    CaseConfigParamInput_Refine,
    CaseConfigParamInput_RefineType,
    CaseConfigParamInput_NRQ,
    CaseConfigParamInput_Milvus_use_partition_key,
    CaseConfigParamInput_Milvus_force_merge_enabled,
    CaseConfigParamInput_Milvus_force_merge_target_size_mb,
]
MilvusPerformanceConfig = [
    CaseConfigParamInput_IndexType,
    CaseConfigParamInput_M,
    CaseConfigParamInput_EFConstruction_Milvus,
    CaseConfigParamInput_EF_Milvus,
    CaseConfigParamInput_SearchList,
    CaseConfigParamInput_Nlist,
    CaseConfigParamInput_with_raw_data,
    CaseConfigParamInput_reorder_k,
    CaseConfigParamInput_Nprobe,
    CaseConfigParamInput_M_PQ,
    CaseConfigParamInput_Nbits_PQ,
    CaseConfigParamInput_RBQBitsQuery,
    CaseConfigParamInput_NRQ,
    CaseConfigParamInput_intermediate_graph_degree,
    CaseConfigParamInput_graph_degree,
    CaseConfigParamInput_itopk_size,
    CaseConfigParamInput_team_size,
    CaseConfigParamInput_search_width,
    CaseConfigParamInput_min_iterations,
    CaseConfigParamInput_max_iterations,
    CaseConfigParamInput_build_algo,
    CaseConfigParamInput_cache_dataset_on_device,
    CaseConfigParamInput_refine_ratio,
    CaseConfigParamInput_SQType,
    CaseConfigParamInput_Refine,
    CaseConfigParamInput_RefineType,
    CaseConfigParamInput_RefineK,
    CaseConfigParamInput_Milvus_use_partition_key,
    CaseConfigParamInput_Milvus_force_merge_enabled,
    CaseConfigParamInput_Milvus_force_merge_target_size_mb,
]


MilvusFtsConfig = [
    CaseConfigParamInput_IndexType_FTS,
    CaseConfigParamInput_FTS_inverted_index_algo,
    CaseConfigParamInput_FTS_bm25_k1,
    CaseConfigParamInput_FTS_bm25_b,
    CaseConfigParamInput_FTS_analyzer_tokenizer,
    CaseConfigParamInput_FTS_analyzer_enable_lowercase,
    CaseConfigParamInput_FTS_analyzer_max_token_length,
    CaseConfigParamInput_FTS_analyzer_stop_words,
    CaseConfigParamInput_FTS_drop_ratio_search,
    CaseConfigParamInput_Milvus_force_merge_enabled,
    CaseConfigParamInput_Milvus_force_merge_target_size_mb,
]

ZillizCloudFtsConfig = [
    CaseConfigParamInput_IndexType_FTS,
    CaseConfigParamInput_ZillizLevel,
    CaseConfigParamInput_Milvus_force_merge_enabled,
    CaseConfigParamInput_Milvus_force_merge_target_size_mb,
]

ElasticCloudFtsConfig = []
VespaFtsConfig = []
OSSOpenSearchFtsConfig = []
TurboPufferFtsConfig = []

WeaviateLoadConfig = [
    CaseConfigParamInput_MaxConnections,
    CaseConfigParamInput_EFConstruction_Weaviate,
]
WeaviatePerformanceConfig = [
    CaseConfigParamInput_MaxConnections,
    CaseConfigParamInput_EFConstruction_Weaviate,
    CaseConfigParamInput_EF_Weaviate,
]

ESLoadingConfig = [
    CaseConfigParamInput_IndexType_ES,
    CaseConfigParamInput_NumShards_ES,
    CaseConfigParamInput_NumReplica_ES,
    CaseConfigParamInput_RefreshInterval_ES,
    CaseConfigParamInput_EFConstruction_ES,
    CaseConfigParamInput_M_ES,
]
ESPerformanceConfig = [
    CaseConfigParamInput_IndexType_ES,
    CaseConfigParamInput_NumShards_ES,
    CaseConfigParamInput_NumReplica_ES,
    CaseConfigParamInput_RefreshInterval_ES,
    CaseConfigParamInput_EFConstruction_ES,
    CaseConfigParamInput_M_ES,
    CaseConfigParamInput_NumCandidates_ES,
    CaseConfigParamInput_UseRescore_ES,
    CaseConfigParamInput_OversampleRatio_ES,
    CaseConfigParamInput_UseRouting_ES,
]

AWSOpensearchLoadingConfig = [
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
]
AWSOpenSearchPerformanceConfig = [
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_EF_SEARCH_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
]

AliyunOpensearchLoadingConfig = []
AliyunOpenSearchPerformanceConfig = [
    CaseConfigParamInput_EF_SEARCH_AliyunOpensearch,
]

PgVectorLoadingConfig = [
    CaseConfigParamInput_IndexType_PgVector,
    CaseConfigParamInput_Lists_PgVector,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVector,
    CaseConfigParamInput_QuantizationType_PgVector,
    CaseConfigParamInput_TableQuantizationType_PgVector,
    CaseConfigParamInput_maintenance_work_mem_PgVector,
    CaseConfigParamInput_max_parallel_workers_PgVector,
]
PgVectorPerformanceConfig = [
    CaseConfigParamInput_IndexType_PgVector,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVector,
    CaseConfigParamInput_EFSearch_PgVector,
    CaseConfigParamInput_Lists_PgVector,
    CaseConfigParamInput_Probes_PgVector,
    CaseConfigParamInput_QuantizationType_PgVector,
    CaseConfigParamInput_TableQuantizationType_PgVector,
    CaseConfigParamInput_maintenance_work_mem_PgVector,
    CaseConfigParamInput_max_parallel_workers_PgVector,
    CaseConfigParamInput_reranking_PgVector,
    CaseConfigParamInput_reranking_metric_PgVector,
    CaseConfigParamInput_quantized_fetch_limit_PgVector,
]

PolarDBPgLoadingConfig = [
    CaseConfigParamInput_IndexType_PolarDBPG,
    CaseConfigParamInput_PostLoadIndex_PolarDBPG,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVector,
    CaseConfigParamInput_QuantizationType_PgVector,
    CaseConfigParamInput_TableQuantizationType_PgVector,
    CaseConfigParamInput_HnswQuantization_PolarDBPG,
    CaseConfigParamInput_PQM_PolarDBPG,
    CaseConfigParamInput_TrainSamples_PolarDBPG,
    CaseConfigParamInput_QuantizationNbits_PolarDBPG,
    CaseConfigParamInput_maintenance_work_mem_PgVector,
    CaseConfigParamInput_max_parallel_workers_PgVector,
    CaseConfigParamInput_GraphCache_PolarDBPG,
    CaseConfigParamInput_GraphCacheTimeout_PolarDBPG,
]

PolarDBPgPerformanceConfig = [
    CaseConfigParamInput_IndexType_PolarDBPG,
    CaseConfigParamInput_PostLoadIndex_PolarDBPG,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVector,
    CaseConfigParamInput_EFSearch_PgVector,
    CaseConfigParamInput_QuantizationType_PgVector,
    CaseConfigParamInput_TableQuantizationType_PgVector,
    CaseConfigParamInput_HnswQuantization_PolarDBPG,
    CaseConfigParamInput_PQM_PolarDBPG,
    CaseConfigParamInput_TrainSamples_PolarDBPG,
    CaseConfigParamInput_QuantizationNbits_PolarDBPG,
    CaseConfigParamInput_maintenance_work_mem_PgVector,
    CaseConfigParamInput_max_parallel_workers_PgVector,
    CaseConfigParamInput_reranking_PgVector,
    CaseConfigParamInput_reranking_metric_PgVector,
    CaseConfigParamInput_quantized_fetch_limit_PgVector,
    CaseConfigParamInput_GraphCache_PolarDBPG,
    CaseConfigParamInput_GraphCacheTimeout_PolarDBPG,
    CaseConfigParamInput_IterativeScan_PolarDBPG,
]

PgSVSLoadingConfig = [
    CaseConfigParamInput_IndexType_PgSVS,
    CaseConfigParamInput_graph_degree_PgSVS,
    CaseConfigParamInput_alpha_PgSVS,
    CaseConfigParamInput_build_window_size_PgSVS,
    CaseConfigParamInput_compression_type_PgSVS,
    CaseConfigParamInput_compression_primary_PgSVS,
    CaseConfigParamInput_compression_secondary_PgSVS,
    CaseConfigParamInput_leanvec_dims_PgSVS,
    CaseConfigParamInput_normalize_cosine_PgSVS,
    CaseConfigParamInput_quantization_type_PgSVS,
    CaseConfigParamInput_table_quantization_type_PgSVS,
    CaseConfigParamInput_use_search_history_PgSVS,
    CaseConfigParamInput_maintenance_work_mem_PgSVS,
    CaseConfigParamInput_max_parallel_workers_PgSVS,
]
PgSVSPerformanceConfig = [
    CaseConfigParamInput_IndexType_PgSVS,
    CaseConfigParamInput_graph_degree_PgSVS,
    CaseConfigParamInput_alpha_PgSVS,
    CaseConfigParamInput_build_window_size_PgSVS,
    CaseConfigParamInput_compression_type_PgSVS,
    CaseConfigParamInput_compression_primary_PgSVS,
    CaseConfigParamInput_compression_secondary_PgSVS,
    CaseConfigParamInput_leanvec_dims_PgSVS,
    CaseConfigParamInput_normalize_cosine_PgSVS,
    CaseConfigParamInput_quantization_type_PgSVS,
    CaseConfigParamInput_table_quantization_type_PgSVS,
    CaseConfigParamInput_use_search_history_PgSVS,
    CaseConfigParamInput_search_window_size_PgSVS,
    CaseConfigParamInput_maintenance_work_mem_PgSVS,
    CaseConfigParamInput_max_parallel_workers_PgSVS,
]

PgVectoRSLoadingConfig = [
    CaseConfigParamInput_IndexType_PgVectoRS,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVectoRS,
    CaseConfigParamInput_Nlist,
    CaseConfigParamInput_QuantizationType_PgVectoRS,
    CaseConfigParamInput_QuantizationRatio_PgVectoRS,
    CaseConfigParamInput_max_parallel_workers_PgVectorRS,
]

PgVectoRSPerformanceConfig = [
    CaseConfigParamInput_IndexType_PgVectoRS,
    CaseConfigParamInput_m,
    CaseConfigParamInput_EFConstruction_PgVectoRS,
    CaseConfigParamInput_EFSearch_PgVectoRS,
    CaseConfigParamInput_Nlist,
    CaseConfigParamInput_Nprobe,
    CaseConfigParamInput_QuantizationType_PgVectoRS,
    CaseConfigParamInput_QuantizationRatio_PgVectoRS,
    CaseConfigParamInput_max_parallel_workers_PgVectorRS,
]

ZillizCloudPerformanceConfig = [
    CaseConfigParamInput_ZillizLevel,
    CaseConfigParamInput_Milvus_force_merge_enabled,
    CaseConfigParamInput_Milvus_force_merge_target_size_mb,
]

PgVectorScaleLoadingConfig = [
    CaseConfigParamInput_IndexType_PgVectorScale,
    CaseConfigParamInput_num_neighbors,
    CaseConfigParamInput_storage_layout,
    CaseConfigParamInput_search_list_size,
    CaseConfigParamInput_max_alpha,
]

PgVectorScalePerformanceConfig = [
    CaseConfigParamInput_IndexType_PgVectorScale,
    CaseConfigParamInput_num_neighbors,
    CaseConfigParamInput_storage_layout,
    CaseConfigParamInput_search_list_size,
    CaseConfigParamInput_max_alpha,
    CaseConfigParamInput_query_rescore,
    CaseConfigParamInput_query_search_list_size,
]

PgDiskANNLoadConfig = [
    CaseConfigParamInput_IndexType_PgDiskANN,
    CaseConfigParamInput_max_neighbors_PgDiskANN,
    CaseConfigParamInput_l_value_ib,
]

PgDiskANNPerformanceConfig = [
    CaseConfigParamInput_IndexType_PgDiskANN,
    CaseConfigParamInput_reranking_PgDiskANN,
    CaseConfigParamInput_max_neighbors_PgDiskANN,
    CaseConfigParamInput_l_value_ib,
    CaseConfigParamInput_l_value_is,
    CaseConfigParamInput_maintenance_work_mem_PgDiskANN,
    CaseConfigParamInput_max_parallel_workers_PgDiskANN,
    CaseConfigParamInput_pq_param_num_chunks_PgDiskANN,
    CaseConfigParamInput_quantized_fetch_limit_PgDiskANN,
    CaseConfigParamInput_reranking_metric_PgDiskANN,
]


AlloyDBLoadConfig = [
    CaseConfigParamInput_IndexType_AlloyDB,
    CaseConfigParamInput_num_leaves_AlloyDB,
    CaseConfigParamInput_max_num_levels_AlloyDB,
    CaseConfigParamInput_enable_pca_AlloyDB,
    CaseConfigParamInput_quantizer_AlloyDB,
    CaseConfigParamInput_maintenance_work_mem_AlloyDB,
    CaseConfigParamInput_max_parallel_workers_AlloyDB,
]

AlloyDBPerformanceConfig = [
    CaseConfigParamInput_IndexType_AlloyDB,
    CaseConfigParamInput_num_leaves_AlloyDB,
    CaseConfigParamInput_max_num_levels_AlloyDB,
    CaseConfigParamInput_enable_pca_AlloyDB,
    CaseConfigParamInput_quantizer_AlloyDB,
    CaseConfigParamInput_num_search_threads_AlloyDB,
    CaseConfigParamInput_num_leaves_to_search_AlloyDB,
    CaseConfigParamInput_max_num_prefetch_datasets_AlloyDB,
    CaseConfigParamInput_max_top_neighbors_buffer_size_AlloyDB,
    CaseConfigParamInput_pre_reordering_num_neighbors_AlloyDB,
    CaseConfigParamInput_maintenance_work_mem_AlloyDB,
    CaseConfigParamInput_max_parallel_workers_AlloyDB,
]

LakebaseVectorLoadingConfig = [
    CaseConfigParamInput_IndexType_LakebaseVector,
    CaseConfigParamInput_max_parallel_workers_LakebaseVector,
]

LakebaseVectorPerformanceConfig = [
    CaseConfigParamInput_IndexType_LakebaseVector,
    CaseConfigParamInput_max_parallel_workers_LakebaseVector,
    CaseConfigParamInput_Probes_LakebaseVector,
    CaseConfigParamInput_Epsilon_LakebaseVector,
]

AliyunElasticsearchLoadingConfig = [
    CaseConfigParamInput_IndexType_ES,
    CaseConfigParamInput_NumShards_ES,
    CaseConfigParamInput_NumReplica_ES,
    CaseConfigParamInput_RefreshInterval_ES,
    CaseConfigParamInput_EFConstruction_AliES,
    CaseConfigParamInput_M_AliES,
]
AliyunElasticsearchPerformanceConfig = [
    CaseConfigParamInput_IndexType_ES,
    CaseConfigParamInput_NumShards_ES,
    CaseConfigParamInput_NumReplica_ES,
    CaseConfigParamInput_RefreshInterval_ES,
    CaseConfigParamInput_EFConstruction_AliES,
    CaseConfigParamInput_M_AliES,
    CaseConfigParamInput_NumCandidates_AliES,
    CaseConfigParamInput_UseRescore_ES,
    CaseConfigParamInput_OversampleRatio_ES,
    CaseConfigParamInput_UseRouting_ES,
]

TencentElasticsearchLoadingConfig = [
    CaseConfigParamInput_EFConstruction_TES,
    CaseConfigParamInput_M_TES,
    CaseConfigParamInput_IndexType_TES,
]
TencentElasticsearchPerformanceConfig = [
    CaseConfigParamInput_EFConstruction_TES,
    CaseConfigParamInput_M_TES,
    CaseConfigParamInput_NumCandidates_TES,
]

MongoDBLoadingConfig = [
    CaseConfigParamInput_MongoDBQuantizationType,
]
MongoDBPerformanceConfig = [
    CaseConfigParamInput_MongoDBQuantizationType,
    CaseConfigParamInput_MongoDBNumCandidatesRatio,
    CaseConfigParamInput_MongoDBExact,
]

CockroachDBLoadingConfig = [
    CaseConfigParamInput_IndexType_CockroachDB,
    CaseConfigParamInput_MinPartitionSize_CockroachDB,
    CaseConfigParamInput_MaxPartitionSize_CockroachDB,
    CaseConfigParamInput_BuildBeamSize_CockroachDB,
    CaseConfigParamInput_VectorSearchBeamSize_CockroachDB,
]
CockroachDBPerformanceConfig = [
    CaseConfigParamInput_IndexType_CockroachDB,
    CaseConfigParamInput_MinPartitionSize_CockroachDB,
    CaseConfigParamInput_MaxPartitionSize_CockroachDB,
    CaseConfigParamInput_BuildBeamSize_CockroachDB,
    CaseConfigParamInput_VectorSearchBeamSize_CockroachDB,
]

OceanBaseLoadConfig = [
    CaseConfigParamInput_IndexType_OceanBase,
    CaseConfigParamInput_m_OceanBase,
    CaseConfigParamInput_EFConstruction_OceanBase,
    CaseConfigParamInput_ef_search_OceanBase,
    CaseConfigParamInput_Nlist,
    CaseConfigParamInput_sample_per_nlist_OceanBase,
    CaseConfigParamInput_Nbits_PQ,
    CaseConfigParamInput_M_PQ,
    CaseConfigParamInput_ivf_nprobes_OceanBase,
]
OceanBasePerformanceConfig = OceanBaseLoadConfig

MariaDBLoadingConfig = [
    CaseConfigParamInput_IndexType_MariaDB,
    CaseConfigParamInput_StorageEngine_MariaDB,
    CaseConfigParamInput_M_MariaDB,
    CaseConfigParamInput_CacheSize_MariaDB,
]
MariaDBPerformanceConfig = [
    CaseConfigParamInput_IndexType_MariaDB,
    CaseConfigParamInput_StorageEngine_MariaDB,
    CaseConfigParamInput_M_MariaDB,
    CaseConfigParamInput_CacheSize_MariaDB,
    CaseConfigParamInput_EFSearch_MariaDB,
]

VespaLoadingConfig = [
    CaseConfigParamInput_IndexType_Vespa,
    CaseConfigParamInput_QuantizationType_Vespa,
    CaseConfigParamInput_M_Vespa,
    CaseConfigParamInput_EF_Milvus,
    CaseConfigParamInput_EFConstruction_Vespa,
]
VespaPerformanceConfig = VespaLoadingConfig

AliSQLLoadingConfig = [
    CaseConfigParamInput_IndexType_AliSQL,
    CaseConfigParamInput_M_AliSQL,
]
AliSQLPerformanceConfig = [
    CaseConfigParamInput_IndexType_AliSQL,
    CaseConfigParamInput_M_AliSQL,
    CaseConfigParamInput_EFSearch_AliSQL,
]

CaseConfigParamInput_IndexType_KiviDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.Flat.value,
        ],
    },
)

CaseConfigParamInput_M_KiviDB = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputHelp="HNSW M: max neighbors per node",
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 64,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_EFConstruction_KiviDB = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputHelp="HNSW EF_CONSTRUCTION: candidate list size while building",
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 1024,
        "value": 200,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_EFRuntime_KiviDB = CaseConfigInput(
    label=CaseConfigParamType.ef_runtime,
    inputHelp="HNSW EF_RUNTIME: candidate list size per query (server default 10)",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": MAX_STREAMLIT_INT,
        "value": 10,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

_LANCEDB_IVF_INDEXES = {
    IndexType.IVFFlat.value,
    IndexType.IVFPQ.value,
    IndexType.IVF_SQ.value,
    IndexType.IVF_RQ.value,
    IndexType.IVF_HNSW_SQ.value,
    IndexType.IVF_HNSW_PQ.value,
    IndexType.HNSW.value,  # backward compat alias of IVF_HNSW_SQ
}
_LANCEDB_PQ_INDEXES = {
    IndexType.IVFPQ.value,
    IndexType.IVF_HNSW_PQ.value,
}
_LANCEDB_IVF_TRAINING_INDEXES = {
    IndexType.IVFFlat.value,
    IndexType.IVFPQ.value,
    IndexType.IVF_SQ.value,
    IndexType.IVF_RQ.value,
}
_LANCEDB_HNSW_INDEXES = {
    IndexType.IVF_HNSW_SQ.value,
    IndexType.IVF_HNSW_PQ.value,
    IndexType.HNSW.value,
}

CaseConfigParamInput_IndexType_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="AUTOINDEX = IVFPQ with default parameters; IVF_FLAT/SQ/RQ/PQ and IVF_HNSW_SQ/PQ for Lance vector indexes. A scalar B-tree is a separate option and can be combined with any of these",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.NONE.value,
            IndexType.AUTOINDEX.value,
            IndexType.IVFFlat.value,
            IndexType.IVFPQ.value,
            IndexType.IVF_SQ.value,
            IndexType.IVF_RQ.value,
            IndexType.IVF_HNSW_SQ.value,
            IndexType.IVF_HNSW_PQ.value,
        ],
    },
)

CaseConfigParamInput_ScalarIndex_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.scalar_index,
    displayLabel="Scalar Index",
    inputHelp="Optional B-tree built in addition to the vector index. Accelerates id range filters and label equality filters",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.NONE.value,
            IndexType.BTREE.value,
        ],
    },
)

CaseConfigParamInput_ScalarColumn_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.scalar_column,
    displayLabel="Scalar Index Column",
    inputHelp="Column for the scalar B-tree. Label-filter cases predicate on label; range filters predicate on id",
    inputType=InputType.Option,
    inputConfig={
        "options": ["id", "label"],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.scalar_index, IndexType.NONE.value)
    == IndexType.BTREE.value,
)

CaseConfigParamInput_num_partitions_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.num_partitions,
    displayLabel="Number of Partitions",
    inputHelp="Number of partitions (clusters) for IVF indexes. Default (when 0): sqrt(num_rows)",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 10000,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_IVF_INDEXES,
)

CaseConfigParamInput_num_sub_vectors_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.num_sub_vectors,
    displayLabel="Number of Sub-vectors",
    inputHelp="Number of sub-vectors for PQ. Default (when 0): dim/16 or dim/8",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1000,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_PQ_INDEXES,
)

CaseConfigParamInput_num_bits_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.nbits,
    displayLabel="Number of Bits",
    inputHelp="Number of bits per sub-vector.",
    inputType=InputType.Option,
    inputConfig={
        "options": [4, 8],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.IVFPQ.value,
)

CaseConfigParamInput_num_bits_LanceDB_RQ = CaseConfigInput(
    label=CaseConfigParamType.nbits,
    displayLabel="Number of Bits",
    inputHelp="RabitQ bits per dimension. Lance default: 1",
    inputType=InputType.Option,
    inputConfig={
        "options": [1, 2, 4, 8],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.IVF_RQ.value,
)

CaseConfigParamInput_sample_rate_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.sample_rate,
    displayLabel="Sample Rate",
    inputHelp="Sample rate for training. Higher values are more accurate but slower",
    inputType=InputType.Number,
    inputConfig={
        "min": 16,
        "max": 1024,
        "value": 256,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_IVF_TRAINING_INDEXES,
)

CaseConfigParamInput_max_iterations_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.max_iterations,
    displayLabel="Max Iterations",
    inputHelp="Maximum iterations for k-means clustering",
    inputType=InputType.Number,
    inputConfig={
        "min": 10,
        "max": 200,
        "value": 50,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_IVF_TRAINING_INDEXES,
)

CaseConfigParamInput_m_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.m,
    displayLabel="m",
    inputHelp="m parameter in HNSW",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1000,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_HNSW_INDEXES,
)

CaseConfigParamInput_ef_construction_LanceDB = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    displayLabel="ef_construction",
    inputHelp="ef_construction parameter in HNSW",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 1000,
        "value": 0,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) in _LANCEDB_HNSW_INDEXES,
)

CaseConfigParamInput_IndexType_Zvec = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputType=InputType.Option,
    inputConfig={"options": [IndexType.HNSW.value, IndexType.DISKANN.value]},
    inputHelp="Select the Zvec index algorithm. HNSW is the default; use separate paths for different algorithms.",
)

CaseConfigParamInput_M_Zvec = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 50},
    inputHelp="HNSW graph parameter M.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, IndexType.HNSW.value) == IndexType.HNSW.value,
)

CaseConfigParamInput_ef_construction_Zvec = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 500},
    inputHelp="HNSW construction candidate list size.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, IndexType.HNSW.value) == IndexType.HNSW.value,
)

CaseConfigParamInput_ef_search_Zvec = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 300},
    inputHelp="HNSW query candidate list size.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, IndexType.HNSW.value) == IndexType.HNSW.value,
)

CaseConfigParamInput_quantize_type_Zvec = CaseConfigInput(
    label=CaseConfigParamType.quantize_type,
    displayLabel="quantize_type (empty = FP32)",
    inputType=InputType.Option,
    inputConfig={"options": ["", "fp16", "int8"]},
    inputHelp="HNSW scalar quantization. Leave empty for unquantized FP32 vectors.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, IndexType.HNSW.value) == IndexType.HNSW.value,
)

CaseConfigParamInput_is_using_refiner_Zvec = CaseConfigInput(
    label=CaseConfigParamType.is_using_refiner,
    inputType=InputType.Bool,
    inputConfig={"value": False},
    inputHelp="Refine HNSW ef_search candidates to top-k with unquantized vectors.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, IndexType.HNSW.value) == IndexType.HNSW.value,
)

CaseConfigParamInput_max_degree_Zvec = CaseConfigInput(
    label=CaseConfigParamType.max_degree,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": 100, "value": 64},
    inputHelp="DiskANN graph out-degree.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType) == IndexType.DISKANN.value,
)

CaseConfigParamInput_build_list_size_Zvec = CaseConfigInput(
    label=CaseConfigParamType.build_list_size,
    inputType=InputType.Number,
    inputConfig={"min": 10, "max": 100, "value": 100},
    inputHelp="DiskANN construction candidate list size.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType) == IndexType.DISKANN.value,
)

CaseConfigParamInput_search_list_size_Zvec = CaseConfigInput(
    label=CaseConfigParamType.search_list_size,
    inputType=InputType.Number,
    inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 300},
    inputHelp="DiskANN query candidate list size; the engine uses at least top-k.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType) == IndexType.DISKANN.value,
)

CaseConfigParamInput_pq_chunk_num_Zvec = CaseConfigInput(
    label=CaseConfigParamType.pq_chunk_num,
    inputType=InputType.Number,
    inputConfig={"min": 0, "max": 1024, "value": 0},
    inputHelp="DiskANN PQ bytes per vector. 0 selects automatically; nonzero must not exceed the vector dimension.",
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType) == IndexType.DISKANN.value,
)

CaseConfigParamInput_IndexType_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.IVFPQ.value,
            IndexType.IVFBQ.value,
        ],
    },
)

CaseConfigParamInput_M_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100,
        "value": 16,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value,
    inputHelp="Hnsw M",
)

CaseConfigParamInput_EFConstruction_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 100,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value,
    inputHelp="Ef construction",
)

CaseConfigParamInput_Nlist_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.Nlist,
    inputType=InputType.Number,
    inputConfig={
        "min": 2,
        "max": 1000000,
        "value": 10000,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="N list",
)

CaseConfigParamInput_Centroids_Hnsw_M_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.centroids_hnsw_M,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100,
        "value": 32,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Centroids Hnsw M",
)

CaseConfigParamInput_Centroids_Hnsw_Ef_Construct = CaseConfigInput(
    label=CaseConfigParamType.centroids_hnsw_efConstruction,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 500,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Centroids Hnsw Ef Construct",
)


CaseConfigParamInput_Centroids_Hnsw_Ef_Search = CaseConfigInput(
    label=CaseConfigParamType.centroids_hnsw_efSearch,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 200,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Centroids Hnsw Ef Search",
)

CaseConfigParamInput_Exbits_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.exbits,
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 8,
        "value": 0,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Exbits",
)


class FilterType(Enum):
    POST_FILTER = "post_filter"
    PRE_FILTER = "pre_filter"
    EFFICIENT_FILTER = "efficient_filter"


CaseConfigParamInput_FilterType_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.filter_type,
    inputType=InputType.Option,
    inputConfig={
        "options": [FilterType.EFFICIENT_FILTER.value, FilterType.POST_FILTER.value, FilterType.PRE_FILTER.value],
    },
    inputHelp="Filter type",
)

CaseConfigParamInput_EFSearch_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.efSearch,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 100,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value,
    inputHelp="Ef search",
)

CaseConfigParamInput_Nprobe_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.Nprobe,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1000,
        "value": 100,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="N probe",
)

CaseConfigParamInput_ReorderFactor_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.reorder_factor,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 200,
        "value": 2,
    },
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.HNSW.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Reorder factor",
)

CaseConfigParamInput_ClientRefactor_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.client_refactor,
    inputType=InputType.Bool,
    inputConfig={"value": False},
    isDisplayed=lambda config: config[CaseConfigParamType.IndexType] == IndexType.IVFPQ.value
    or config[CaseConfigParamType.IndexType] == IndexType.IVFBQ.value,
    inputHelp="Whether to use client refactor",
)

CaseConfigParamInput_KExpandScope_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.k_expand_scope,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 1000,
    },
    inputHelp="K expand scope",
)

CaseConfigParamInput_NumberOfRegions_Lindorm = CaseConfigInput(
    label=CaseConfigParamType.number_of_regions,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100,
        "value": 1,
    },
    inputHelp="Vector number of regions",
)

LanceDBLoadConfig = [
    CaseConfigParamInput_IndexType_LanceDB,
    CaseConfigParamInput_ScalarIndex_LanceDB,
    CaseConfigParamInput_ScalarColumn_LanceDB,
    CaseConfigParamInput_num_partitions_LanceDB,
    CaseConfigParamInput_num_sub_vectors_LanceDB,
    CaseConfigParamInput_num_bits_LanceDB,
    CaseConfigParamInput_num_bits_LanceDB_RQ,
    CaseConfigParamInput_sample_rate_LanceDB,
    CaseConfigParamInput_max_iterations_LanceDB,
    CaseConfigParamInput_m_LanceDB,
    CaseConfigParamInput_ef_construction_LanceDB,
]

LanceDBPerformanceConfig = LanceDBLoadConfig

ZvecLoadConfig = [
    CaseConfigParamInput_IndexType_Zvec,
    CaseConfigParamInput_M_Zvec,
    CaseConfigParamInput_ef_construction_Zvec,
    CaseConfigParamInput_quantize_type_Zvec,
    CaseConfigParamInput_max_degree_Zvec,
    CaseConfigParamInput_build_list_size_Zvec,
    CaseConfigParamInput_pq_chunk_num_Zvec,
]

ZvecPerformanceConfig = [
    *ZvecLoadConfig,
    CaseConfigParamInput_ef_search_Zvec,
    CaseConfigParamInput_is_using_refiner_Zvec,
    CaseConfigParamInput_search_list_size_Zvec,
]

KiviDBLoadConfig = [
    CaseConfigParamInput_IndexType_KiviDB,
    CaseConfigParamInput_M_KiviDB,
    CaseConfigParamInput_EFConstruction_KiviDB,
]
KiviDBPerformanceConfig = [
    CaseConfigParamInput_IndexType_KiviDB,
    CaseConfigParamInput_M_KiviDB,
    CaseConfigParamInput_EFConstruction_KiviDB,
    CaseConfigParamInput_EFRuntime_KiviDB,
]

AWSOpensearchLoadingConfig = [
    CaseConfigParamInput_REFRESH_INTERVAL_AWSOpensearch,
    CaseConfigParamInput_ENGINE_NAME_AWSOpensearch,
    CaseConfigParamInput_METRIC_TYPE_NAME_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_SHARDS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_REPLICAS_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_INDEXING_CLIENTS_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_MEMORY_OPTIMIZED_SEARCH_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_DURING_FORCE_MERGE_AWSOpensearch,
]

AWSOpenSearchPerformanceConfig = [
    CaseConfigParamInput_REFRESH_INTERVAL_AWSOpensearch,
    CaseConfigParamInput_EF_SEARCH_AWSOpensearch,
    CaseConfigParamInput_ENGINE_NAME_AWSOpensearch,
    CaseConfigParamInput_METRIC_TYPE_NAME_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_SHARDS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_REPLICAS_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_INDEXING_CLIENTS_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_MEMORY_OPTIMIZED_SEARCH_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_DURING_FORCE_MERGE_AWSOpensearch,
]


OSSOpensearchLoadingConfig = [
    CaseConfigParamInput_ON_DISK_OSSOpensearch,
    CaseConfigParamInput_COMPRESSION_LEVEL_OSSOpensearch,
    CaseConfigParamInput_ENGINE_NAME_OSSOpensearch,
    CaseConfigParamInput_METRIC_TYPE_NAME_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_QUANTIZATION_TYPE_LUCENE_OSSOpensearch,
    CaseConfigParamInput_QUANTIZATION_TYPE_FAISS_OSSOpensearch,
    CaseConfigParamInput_CONFIDENCE_INTERVAL_OSSOpensearch,
    CaseConfigParamInput_CLIP_OSSOpensearch,
    CaseConfigParamInput_REFRESH_INTERVAL_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_SHARDS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_REPLICAS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_INDEXING_CLIENTS_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
    CaseConfigParamInput_MEMORY_OPTIMIZED_SEARCH_AWSOpensearch,
]

OSSOpenSearchPerformanceConfig = [
    CaseConfigParamInput_ON_DISK_OSSOpensearch,
    CaseConfigParamInput_COMPRESSION_LEVEL_OSSOpensearch,
    CaseConfigParamInput_OVERSAMPLE_FACTOR_OSSOpensearch,
    CaseConfigParamInput_EF_SEARCH_AWSOpensearch,
    CaseConfigParamInput_ENGINE_NAME_OSSOpensearch,
    CaseConfigParamInput_METRIC_TYPE_NAME_AWSOpensearch,
    CaseConfigParamInput_M_AWSOpensearch,
    CaseConfigParamInput_EFConstruction_AWSOpensearch,
    CaseConfigParamInput_QUANTIZATION_TYPE_LUCENE_OSSOpensearch,
    CaseConfigParamInput_QUANTIZATION_TYPE_FAISS_OSSOpensearch,
    CaseConfigParamInput_CONFIDENCE_INTERVAL_OSSOpensearch,
    CaseConfigParamInput_CLIP_OSSOpensearch,
    CaseConfigParamInput_REFRESH_INTERVAL_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_SHARDS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_REPLICAS_AWSOpensearch,
    CaseConfigParamInput_NUMBER_OF_INDEXING_CLIENTS_AWSOpensearch,
    CaseConfigParamInput_INDEX_THREAD_QTY_AWSOpensearch,
    CaseConfigParamInput_REPLICATION_TYPE_AWSOpensearch,
    CaseConfigParamInput_KNN_DERIVED_SOURCE_ENABLED_AWSOpensearch,
    CaseConfigParamInput_MEMORY_OPTIMIZED_SEARCH_AWSOpensearch,
]

LindormLoadConfig = [
    CaseConfigParamInput_IndexType_Lindorm,
    CaseConfigParamInput_M_Lindorm,
    CaseConfigParamInput_EFConstruction_Lindorm,
    CaseConfigParamInput_Nlist_Lindorm,
    CaseConfigParamInput_Exbits_Lindorm,
    CaseConfigParamInput_NumberOfRegions_Lindorm,
]

LindormPerformanceConfig = [
    CaseConfigParamInput_IndexType_Lindorm,
    CaseConfigParamInput_M_Lindorm,
    CaseConfigParamInput_EFConstruction_Lindorm,
    CaseConfigParamInput_Nlist_Lindorm,
    CaseConfigParamInput_Exbits_Lindorm,
    CaseConfigParamInput_EFSearch_Lindorm,
    CaseConfigParamInput_FilterType_Lindorm,
    CaseConfigParamInput_Nprobe_Lindorm,
    CaseConfigParamInput_ReorderFactor_Lindorm,
    CaseConfigParamInput_ClientRefactor_Lindorm,
    CaseConfigParamInput_KExpandScope_Lindorm,
    CaseConfigParamInput_Centroids_Hnsw_M_Lindorm,
    CaseConfigParamInput_Centroids_Hnsw_Ef_Construct,
    CaseConfigParamInput_Centroids_Hnsw_Ef_Search,
    CaseConfigParamInput_NumberOfRegions_Lindorm,
]

# PolarDB configs
CaseConfigParamInput_IndexType_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
            IndexType.HNSW_PQ.value,
            IndexType.HNSW_SQ.value,
        ],
    },
)

CaseConfigParamInput_M_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 2,
        "max": 1024,
        "value": 16,
    },
    inputHelp="HNSW M parameter",
)

CaseConfigParamInput_EFConstruction_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 8192,
        "value": 200,
    },
    inputHelp="ef_construction",
)

CaseConfigParamInput_EFSearch_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 8192,
        "value": 200,
    },
    inputHelp="ef_search",
)

CaseConfigParamInput_InsertWorkers_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.insert_workers,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 1024,
        "value": 10,
    },
    inputHelp="Number of insert workers",
)

CaseConfigParamInput_PostLoadIndex_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.post_load_index,
    inputType=InputType.Bool,
    inputConfig={
        "value": True,
    },
    inputHelp="Create index after data load via ALTER TABLE",
)

CaseConfigParamInput_PQM_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.pq_m,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 16383,
        "value": 1,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW_PQ.value,
    inputHelp="PQ M parameter",
)

CaseConfigParamInput_PQNbits_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.pq_nbits,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 24,
        "value": 8,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW_PQ.value,
    inputHelp="PQ nbits parameter",
)

CaseConfigParamInput_SQType_PolarDB = CaseConfigInput(
    label=CaseConfigParamType.sq_type,
    inputType=InputType.Option,
    inputConfig={
        "options": [
            "8bit",
            "4bit",
            "8bit_uniform",
            "4bit_uniform",
            "8bit_direct",
            "8bit_direct_signed",
            "fp16",
            "bf16",
            "6bit",
        ],
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW_SQ.value,
    inputHelp="Scalar quantizer type",
)

PolarDBConfig = [
    CaseConfigParamInput_IndexType_PolarDB,
    CaseConfigParamInput_M_PolarDB,
    CaseConfigParamInput_EFConstruction_PolarDB,
    CaseConfigParamInput_EFSearch_PolarDB,
    CaseConfigParamInput_InsertWorkers_PolarDB,
    CaseConfigParamInput_PostLoadIndex_PolarDB,
    CaseConfigParamInput_PQM_PolarDB,
    CaseConfigParamInput_PQNbits_PolarDB,
    CaseConfigParamInput_SQType_PolarDB,
]

# ADBPG (Aliyun AnalyticDB for PostgreSQL) configs
CaseConfigParamInput_Algorithm_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.algorithm,
    inputHelp="Select Nova algorithm variant",
    inputType=InputType.Option,
    inputConfig={
        "options": ["novamr", "novad"],
    },
)

CaseConfigParamInput_HnswM_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.hnsw_m,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 256,
        "value": 16,
    },
    inputHelp="HNSW M parameter",
)

CaseConfigParamInput_EFConstruction_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 2000,
        "value": 200,
    },
    inputHelp="HNSW ef_construction",
)

CaseConfigParamInput_RabitqBits_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.rabitq_bits,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 8,
        "value": 7,
    },
    inputHelp="RaBitQ quantization bits",
)

CaseConfigParamInput_AutoReduction_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.auto_reduction,
    inputType=InputType.Bool,
    inputConfig={"value": False},
    inputHelp="Enable auto_reduction=on for index build",
)

CaseConfigParamInput_EFSearch_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 2000,
        "value": 100,
    },
    inputHelp="fastann.hnsw_ef_search",
)

CaseConfigParamInput_MaxScanPoints_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.max_scan_points,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 100000,
        "value": 2000,
    },
    inputHelp="fastann.hnsw_max_scan_points",
)

CaseConfigParamInput_QuantizeRescoreAmp_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.quantize_rescore_amp,
    inputType=InputType.Float,
    inputConfig={
        "min": 0.0,
        "max": 100.0,
        "value": 1.0,
        "step": 0.1,
    },
    inputHelp="fastann.quantize_rescore_amp",
)

CaseConfigParamInput_NovaAdaptiveGamma_Adbpg = CaseConfigInput(
    label=CaseConfigParamType.nova_adaptive_gamma,
    inputType=InputType.Float,
    inputConfig={
        "min": 0.0,
        "max": 1.0,
        "value": 0.0,
        "step": 0.05,
    },
    inputHelp="fastann.nova_adaptive_gamma",
)

AdbpgLoadConfig = [
    CaseConfigParamInput_Algorithm_Adbpg,
    CaseConfigParamInput_HnswM_Adbpg,
    CaseConfigParamInput_EFConstruction_Adbpg,
    CaseConfigParamInput_RabitqBits_Adbpg,
    CaseConfigParamInput_AutoReduction_Adbpg,
]

AdbpgPerformanceConfig = [
    CaseConfigParamInput_Algorithm_Adbpg,
    CaseConfigParamInput_HnswM_Adbpg,
    CaseConfigParamInput_EFConstruction_Adbpg,
    CaseConfigParamInput_RabitqBits_Adbpg,
    CaseConfigParamInput_AutoReduction_Adbpg,
    CaseConfigParamInput_EFSearch_Adbpg,
    CaseConfigParamInput_MaxScanPoints_Adbpg,
    CaseConfigParamInput_QuantizeRescoreAmp_Adbpg,
    CaseConfigParamInput_NovaAdaptiveGamma_Adbpg,
]

CaseConfigParamInput_m_QdrantLocal = CaseConfigInput(
    label=CaseConfigParamType.m,
    displayLabel="m",
    inputHelp="HNSW index parameter m, the number of edges per node in the index graph",
    inputType=InputType.Number,
    inputConfig={
        "min": 2,
        "max": 1000,
        "value": 16,
    },
)

CaseConfigParamInput_ef_construct_QdrantLocal = CaseConfigInput(
    label=CaseConfigParamType.ef_construct,
    displayLabel="ef_construct",
    inputHelp="HNSW index parameter ef_construct",
    inputType=InputType.Number,
    inputConfig={
        "min": 4,
        "max": 4096,
        "value": 200,
    },
)

CaseConfigParamInput_on_disk_QdrantLocal = CaseConfigInput(
    label=CaseConfigParamType.on_disk,
    displayLabel="on_disk",
    inputHelp="Store the vectors and the HNSW index on disk",
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
)

CaseConfigParamInput_hnsw_ef_QdrantLocal = CaseConfigInput(
    label=CaseConfigParamType.hnsw_ef,
    displayLabel="hnsw_ef",
    inputHelp="HNSW search parameter hnsw_ef, set 0 to use ef_construct for search",
    inputType=InputType.Number,
    inputConfig={
        "min": 0,
        "max": 4096,
        "value": 0,
    },
)

QdrantLocalLoadConfig = [
    CaseConfigParamInput_m_QdrantLocal,
    CaseConfigParamInput_ef_construct_QdrantLocal,
    CaseConfigParamInput_on_disk_QdrantLocal,
]

QdrantLocalPerformanceConfig = [
    *QdrantLocalLoadConfig,
    CaseConfigParamInput_hnsw_ef_QdrantLocal,
]

CaseConfigParamInput_IndexType_SeekDB = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select SeekDB index type",
    inputType=InputType.Option,
    inputConfig={
        "options": [IndexType.HNSW.value],
    },
)

# Bounds match the checks in SeekDB's CREATE VECTOR INDEX (ob_vector_index_util.cpp).
CaseConfigParamInput_m_SeekDB = CaseConfigInput(
    label=CaseConfigParamType.m,
    inputHelp="HNSW graph degree (m) for SeekDB",
    inputType=InputType.Number,
    inputConfig={
        "min": 5,
        "max": 128,
        "value": 16,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_ef_construction_SeekDB = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputHelp="HNSW ef_construction for SeekDB, must be greater than m",
    inputType=InputType.Number,
    inputConfig={
        "min": 8,
        "max": 1000,
        "value": 256,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_ef_search_SeekDB = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputHelp="HNSW ef_search (session var ob_hnsw_ef_search) for SeekDB",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 65535,
        "value": 100,
    },
    isDisplayed=lambda config: config.get(CaseConfigParamType.IndexType, None) == IndexType.HNSW.value,
)

CaseConfigParamInput_reset_resource_limits_SeekDB = CaseConfigInput(
    label=CaseConfigParamType.reset_resource_limits,
    inputType=InputType.Bool,
    displayLabel="Reset resource limits",
    inputHelp="Set the instance-wide memory_limit and cpu_count to 0 (auto) before the run",
    inputConfig={
        "value": False,
    },
)

# SeekDBHNSWConfig requires ef_search even for load-only cases.
SeekDBLoadConfig = [
    CaseConfigParamInput_IndexType_SeekDB,
    CaseConfigParamInput_m_SeekDB,
    CaseConfigParamInput_ef_construction_SeekDB,
    CaseConfigParamInput_ef_search_SeekDB,
    CaseConfigParamInput_reset_resource_limits_SeekDB,
]
SeekDBPerformanceConfig = SeekDBLoadConfig

# Defaults are ClickHouse's own: M=32, ef_construction=128, hnsw_candidate_list_size_for_search=256.
CaseConfigParamInput_M_Clickhouse = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputHelp="HNSW max connections per layer (M), ClickHouse rejects values below 2",
    inputType=InputType.Number,
    inputConfig={
        "min": 2,
        "max": 1024,
        "value": 32,
    },
)

CaseConfigParamInput_EFConstruction_Clickhouse = CaseConfigInput(
    label=CaseConfigParamType.EFConstruction,
    inputHelp="HNSW candidate list size for construction",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 4096,
        "value": 128,
    },
)

CaseConfigParamInput_EF_Clickhouse = CaseConfigInput(
    label=CaseConfigParamType.EF,
    inputHelp="HNSW candidate list size for search (hnsw_candidate_list_size_for_search)",
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 4096,
        "value": 256,
    },
)

ClickhouseLoadConfig = [
    CaseConfigParamInput_M_Clickhouse,
    CaseConfigParamInput_EFConstruction_Clickhouse,
]
ClickhousePerformanceConfig = [
    *ClickhouseLoadConfig,
    CaseConfigParamInput_EF_Clickhouse,
]

# Map DB to config
WarmPerformanceConfig = [
    CaseConfigInput(
        label=CaseConfigParamType.m,
        inputType=InputType.Number,
        inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 16},
        inputHelp="WARM graph degree is 2*m (matching the HNSW layer-0 degree).",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.ef_construction,
        inputType=InputType.Number,
        inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 300},
        inputHelp="Candidate pool size during index construction.",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.ef_search,
        inputType=InputType.Number,
        inputConfig={"min": 1, "max": MAX_STREAMLIT_INT, "value": 128},
        inputHelp="Search candidate pool size; sweep this parameter for the recall/throughput trade-off.",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.rerank,
        inputType=InputType.Number,
        inputConfig={"min": 0, "max": MAX_STREAMLIT_INT, "value": 0},
        inputHelp="Candidates rescored with residual codes; 0 uses max(ef_search, k).",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.code_bits,
        inputType=InputType.Option,
        inputConfig={"options": [4, 8]},
        inputHelp="Traversal code width in bits.",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.residual_bits,
        inputType=InputType.Option,
        inputConfig={"options": [8, 4, 0]},
        inputHelp="Residual code width in bits; 0 disables residual codes.",
    ),
    CaseConfigInput(
        label=CaseConfigParamType.threads,
        inputType=InputType.Number,
        inputConfig={"min": 0, "max": MAX_STREAMLIT_INT, "value": 0},
        inputHelp="Build threads; 0 uses one per core.",
    ),
]

# PolarDB-X configs
CaseConfigParamInput_IndexType_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.IndexType,
    inputHelp="Select Index Type",
    inputType=InputType.Option,
    inputConfig={
        "options": [
            IndexType.HNSW.value,
        ],
    },
)

CaseConfigParamInput_M_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.M,
    inputType=InputType.Number,
    inputConfig={
        "min": 3,
        "max": 127,
        "value": 16,
    },
    inputHelp="HNSW M parameter (max degree per node)",
)

CaseConfigParamInput_EFConstruction_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.ef_construction,
    inputType=InputType.Number,
    inputConfig={
        "min": 5,
        "max": 1000,
        "value": 200,
    },
    inputHelp="ef_construction for HNSW graph building",
)

CaseConfigParamInput_EFSearch_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.ef_search,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 10000,
        "value": 64,
    },
    inputHelp="ef_search for HNSW queries",
)

CaseConfigParamInput_InsertWorkers_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.insert_workers,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 64,
        "value": 1,
    },
    inputHelp="Number of concurrent insert worker threads",
)

CaseConfigParamInput_PostLoadIndex_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.post_load_index,
    inputType=InputType.Bool,
    inputConfig={
        "value": True,
    },
    inputHelp="Create index after loading (True, recommended for Performance) or before loading (False, recommended for Streaming)",
)

CaseConfigParamInput_PostLoadIndex_Load_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.post_load_index,
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
    inputHelp="Create index before loading (False, recommended for Capacity) or after loading (True)",
)

CaseConfigParamInput_HNSWCacheSize_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.hnsw_cache_size,
    inputType=InputType.Number,
    inputConfig={
        "min": 1048576,
        "max": min(0xFFFFFFFF * 65536, MAX_STREAMLIT_INT),
        "step": 1024 * 1024,
        "value": 3 * 1024**3,
    },
    inputHelp="Shared HNSW graph cache size in bytes (default: 3 GiB)",
)

CaseConfigParamInput_WaitTimeout_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.wait_timeout,
    inputType=InputType.Number,
    inputConfig={
        "min": 1,
        "max": 31536000,
        "value": 600,
    },
    inputHelp="Total timeout in seconds for draining the apply backlog",
)

CaseConfigParamInput_Preload_PolarDBX = CaseConfigInput(
    label=CaseConfigParamType.preload,
    inputType=InputType.Bool,
    inputConfig={
        "value": False,
    },
    inputHelp="Explicitly preload the graph cache during optimize",
)

PolarDBXLoadConfig = [
    CaseConfigParamInput_IndexType_PolarDBX,
    CaseConfigParamInput_M_PolarDBX,
    CaseConfigParamInput_EFConstruction_PolarDBX,
    CaseConfigParamInput_InsertWorkers_PolarDBX,
    CaseConfigParamInput_PostLoadIndex_Load_PolarDBX,
    CaseConfigParamInput_HNSWCacheSize_PolarDBX,
]

PolarDBXPerformanceConfig = [
    CaseConfigParamInput_IndexType_PolarDBX,
    CaseConfigParamInput_M_PolarDBX,
    CaseConfigParamInput_EFConstruction_PolarDBX,
    CaseConfigParamInput_EFSearch_PolarDBX,
    CaseConfigParamInput_InsertWorkers_PolarDBX,
    CaseConfigParamInput_PostLoadIndex_PolarDBX,
    CaseConfigParamInput_HNSWCacheSize_PolarDBX,
    CaseConfigParamInput_WaitTimeout_PolarDBX,
    CaseConfigParamInput_Preload_PolarDBX,
]

CASE_CONFIG_MAP = {
    DB.Warm: {
        CaseLabel.Performance: WarmPerformanceConfig,
    },
    DB.Milvus: {
        CaseLabel.Load: MilvusLoadConfig,
        CaseLabel.Performance: MilvusPerformanceConfig,
        CaseLabel.Streaming: MilvusPerformanceConfig,
        CaseLabel.FullTextSearchPerformance: MilvusFtsConfig,
    },
    DB.ZillizCloud: {
        CaseLabel.Performance: ZillizCloudPerformanceConfig,
        CaseLabel.FullTextSearchPerformance: ZillizCloudFtsConfig,
    },
    DB.WeaviateCloud: {
        CaseLabel.Load: WeaviateLoadConfig,
        CaseLabel.Performance: WeaviatePerformanceConfig,
    },
    DB.ElasticCloud: {
        CaseLabel.Load: ESLoadingConfig,
        CaseLabel.Performance: ESPerformanceConfig,
        CaseLabel.FullTextSearchPerformance: ElasticCloudFtsConfig,
    },
    DB.AWSOpenSearch: {
        CaseLabel.Load: AWSOpensearchLoadingConfig,
        CaseLabel.Performance: AWSOpenSearchPerformanceConfig,
    },
    DB.OSSOpenSearch: {
        CaseLabel.Load: OSSOpensearchLoadingConfig,
        CaseLabel.Performance: OSSOpenSearchPerformanceConfig,
        CaseLabel.FullTextSearchPerformance: OSSOpenSearchFtsConfig,
    },
    DB.PgVector: {
        CaseLabel.Load: PgVectorLoadingConfig,
        CaseLabel.Performance: PgVectorPerformanceConfig,
    },
    DB.PolarDBPG: {
        CaseLabel.Load: PolarDBPgLoadingConfig,
        CaseLabel.Performance: PolarDBPgPerformanceConfig,
    },
    DB.PgSVS: {
        CaseLabel.Load: PgSVSLoadingConfig,
        CaseLabel.Performance: PgSVSPerformanceConfig,
    },
    DB.PgVectoRS: {
        CaseLabel.Load: PgVectoRSLoadingConfig,
        CaseLabel.Performance: PgVectoRSPerformanceConfig,
    },
    DB.PgVectorScale: {
        CaseLabel.Load: PgVectorScaleLoadingConfig,
        CaseLabel.Performance: PgVectorScalePerformanceConfig,
    },
    DB.PgDiskANN: {
        CaseLabel.Load: PgDiskANNLoadConfig,
        CaseLabel.Performance: PgDiskANNPerformanceConfig,
    },
    DB.AlloyDB: {
        CaseLabel.Load: AlloyDBLoadConfig,
        CaseLabel.Performance: AlloyDBPerformanceConfig,
    },
    DB.LakebaseVector: {
        CaseLabel.Load: LakebaseVectorLoadingConfig,
        CaseLabel.Performance: LakebaseVectorPerformanceConfig,
    },
    DB.AliyunElasticsearch: {
        CaseLabel.Load: AliyunElasticsearchLoadingConfig,
        CaseLabel.Performance: AliyunElasticsearchPerformanceConfig,
    },
    DB.AliyunOpenSearch: {
        CaseLabel.Load: AliyunOpensearchLoadingConfig,
        CaseLabel.Performance: AliyunOpenSearchPerformanceConfig,
    },
    DB.MongoDB: {
        CaseLabel.Load: MongoDBLoadingConfig,
        CaseLabel.Performance: MongoDBPerformanceConfig,
    },
    DB.MariaDB: {
        CaseLabel.Load: MariaDBLoadingConfig,
        CaseLabel.Performance: MariaDBPerformanceConfig,
    },
    DB.Vespa: {
        CaseLabel.Load: VespaLoadingConfig,
        CaseLabel.Performance: VespaPerformanceConfig,
        CaseLabel.FullTextSearchPerformance: VespaFtsConfig,
    },
    DB.LanceDB: {
        CaseLabel.Load: LanceDBLoadConfig,
        CaseLabel.Performance: LanceDBPerformanceConfig,
    },
    DB.Zvec: {
        CaseLabel.Load: ZvecLoadConfig,
        CaseLabel.Performance: ZvecPerformanceConfig,
    },
    DB.QdrantLocal: {
        CaseLabel.Load: QdrantLocalLoadConfig,
        CaseLabel.Performance: QdrantLocalPerformanceConfig,
    },
    DB.SeekDB: {
        CaseLabel.Load: SeekDBLoadConfig,
        CaseLabel.Performance: SeekDBPerformanceConfig,
    },
    DB.Clickhouse: {
        CaseLabel.Load: ClickhouseLoadConfig,
        CaseLabel.Performance: ClickhousePerformanceConfig,
    },
    DB.TencentElasticsearch: {
        CaseLabel.Load: TencentElasticsearchLoadingConfig,
        CaseLabel.Performance: TencentElasticsearchPerformanceConfig,
    },
    DB.AliSQL: {
        CaseLabel.Load: AliSQLLoadingConfig,
        CaseLabel.Performance: AliSQLPerformanceConfig,
    },
    DB.CockroachDB: {
        CaseLabel.Load: CockroachDBLoadingConfig,
        CaseLabel.Performance: CockroachDBPerformanceConfig,
    },
    DB.OceanBase: {
        CaseLabel.Load: OceanBaseLoadConfig,
        CaseLabel.Performance: OceanBasePerformanceConfig,
    },
    DB.Lindorm: {
        CaseLabel.Load: LindormLoadConfig,
        CaseLabel.Performance: LindormPerformanceConfig,
    },
    DB.PolarDB: {
        CaseLabel.Load: PolarDBConfig,
        CaseLabel.Performance: PolarDBConfig,
    },
    DB.TurboPuffer: {
        CaseLabel.FullTextSearchPerformance: TurboPufferFtsConfig,
    },
    DB.Adbpg: {
        CaseLabel.Load: AdbpgLoadConfig,
        CaseLabel.Performance: AdbpgPerformanceConfig,
    },
    DB.KiviDB: {
        CaseLabel.Load: KiviDBLoadConfig,
        CaseLabel.Performance: KiviDBPerformanceConfig,
    },
    DB.PolarDBX: {
        CaseLabel.Load: PolarDBXLoadConfig,
        CaseLabel.Performance: PolarDBXPerformanceConfig,
    },
}


def get_case_config_inputs(db: DB, case_label: CaseLabel) -> list[CaseConfigInput]:
    db_case_config_map = CASE_CONFIG_MAP.get(db, {})
    if case_label == CaseLabel.Load:
        return db_case_config_map.get(CaseLabel.Load, [])
    if case_label == CaseLabel.Performance or case_label == CaseLabel.Streaming:
        return db_case_config_map.get(CaseLabel.Performance, [])
    elif case_label == CaseLabel.FullTextSearchPerformance:
        return db_case_config_map.get(CaseLabel.FullTextSearchPerformance, [])
    return []
