from __future__ import annotations

from typing import Annotated, Unpack

import click

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from ..api import IndexType
from .config import DotSphericalConfig, DotSphericalIndexConfig, default_vdbb_dir


class DotSphericalVecDBTypedDict(CommonTypedDict):
    db_path: Annotated[
        str,
        click.option(
            "--db-path",
            type=str,
            default=default_vdbb_dir(),
            show_default=True,
            help="Directory for persisted .svdbhnsw/.svdbivf index files.",
        ),
    ]
    mode: Annotated[
        str,
        click.option(
            "--mode",
            type=click.Choice(["hnsw", "ivf"], case_sensitive=False),
            default="hnsw",
            show_default=True,
            help="DOT Spherical VecDB index tier (hnsw or ivf).",
        ),
    ]
    M: Annotated[
        int,
        click.option("--M", "--m", "M", type=int, default=16, show_default=True, help="HNSW graph out-degree M."),
    ]
    ef_construction: Annotated[
        int,
        click.option(
            "--ef-construction",
            type=int,
            default=160,
            show_default=True,
            help="HNSW construction beam width.",
        ),
    ]
    ef_search: Annotated[
        int,
        click.option("--ef-search", type=int, default=96, show_default=True, help="HNSW query beam width."),
    ]
    nlist: Annotated[
        int,
        click.option("--nlist", type=int, default=1024, show_default=True, help="IVF spherical cluster count."),
    ]
    nprobe: Annotated[
        int,
        click.option("--nprobe", type=int, default=48, show_default=True, help="IVF probe count per query."),
    ]
    e8_residual: Annotated[
        bool,
        click.option(
            "--e8-residual/--no-e8-residual",
            default=True,
            show_default=True,
            help="Enable 1.00-bit/dim E8-240 lattice residual reranking.",
        ),
    ]
    rerank_k: Annotated[
        int,
        click.option(
            "--rerank-k",
            type=int,
            default=96,
            show_default=True,
            help="Candidate shortlist for E8/FP16 rerank.",
        ),
    ]
    num_threads: Annotated[
        int,
        click.option(
            "--num-threads",
            type=int,
            default=0,
            show_default=True,
            help="CPU worker threads (0 = auto).",
        ),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(DotSphericalVecDBTypedDict)
def DotSphericalVecDB(**parameters: Unpack[DotSphericalVecDBTypedDict]) -> None:
    """Run VectorDBBench with DOT Spherical VecDB (zero-padding Paley-II 4-bit engine)."""
    mode = parameters["mode"].lower()
    e8_residual = bool(parameters["e8_residual"])
    index_type = IndexType.IVF_RABITQ if mode == "ivf" else (IndexType.HNSW_SQ if e8_residual else IndexType.HNSW)
    db_cfg = DotSphericalConfig(
        db_label=parameters["db_label"],
        db_path=parameters["db_path"],
        num_threads=parameters["num_threads"],
    )
    case_cfg = DotSphericalIndexConfig(
        index=index_type,
        mode=mode,
        M=parameters["M"],
        ef_construction=parameters["ef_construction"],
        ef_search=parameters["ef_search"],
        nlist=parameters["nlist"],
        nprobe=parameters["nprobe"],
        e8_residual=e8_residual,
        rerank_k=parameters["rerank_k"] if e8_residual else 0,
    )
    run(
        db=DB.DotSphericalVecDB,
        db_config=db_cfg,
        db_case_config=case_cfg,
        **parameters,
    )
