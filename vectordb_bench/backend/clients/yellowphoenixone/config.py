from pydantic import BaseModel

from ..api import DBCaseConfig, DBConfig, MetricType


class YellowPhoenixOneConfig(DBConfig):
    """Connection info for the YellowPhoenixOne local engine.

    All fields are local paths (no server): the engine is a single-binary
    graph-ANN walker driven over a shared unix socket (serve-socket).
    """

    engine_bin: str  # glove_engine serve-socket binary
    builder_bin: str  # pq_vamana graph builder binary
    fit_prep: str  # fit_prep.py (ITQ/codebook prep, python+stdlib+numpy)
    workdir: str  # root for per-collection data dirs
    coloc_bin: str = ""  # coloc_build fold binary (optional speed arm)
    coloc: bool = False  # per-edge colocation (opt-in; OFF is faster on 768-d multi-core)
    _extra_empty_skip = frozenset({"db_label", "version", "note"})

    def to_dict(self) -> dict:
        return {
            "engine_bin": self.engine_bin,
            "builder_bin": self.builder_bin,
            "fit_prep": self.fit_prep,
            "workdir": self.workdir,
            "coloc_bin": self.coloc_bin,
            "coloc": self.coloc,
        }


class YellowPhoenixOneIndexConfig(BaseModel, DBCaseConfig):
    """Champion recipe (CHAMPION_RECIPE.md manifest): R32 L400 a1.05 p2
    select=h2 ssg=1 prune=f32. ef is the search-time dial."""

    metric_type: MetricType | None = None
    ef: int = 5120
    R: int = 32
    L: int = 400
    alpha_milli: int = 1050

    def index_param(self) -> dict:
        return {
            "R": self.R,
            "L": self.L,
            "alpha_milli": self.alpha_milli,
            "passes": 2,
            "select": "h2",
            "ssg": 1,
            "prune_mode": "f32",
        }

    def search_param(self) -> dict:
        return {"ef": self.ef}
