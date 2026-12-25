from typing import Annotated, Unpack

import click

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from .config import (
    ByteVerityConfig,
    ByteVerityExactConfig,
    ByteVerityGraphRaBitQ4Config,
    ByteVerityRaBitQ1Config,
    ByteVerityRaBitQ4Config,
)


class ByteVerityTypedDict(CommonTypedDict):
    host: Annotated[
        str,
        click.option("--host", type=str, default="127.0.0.1", help="bv-vectordb-server host (empty for C99 ABI)"),
    ]
    port: Annotated[
        int,
        click.option("--port", type=int, default=19530, help="bv-vectordb-server TCP port"),
    ]
    unix_socket: Annotated[
        str,
        click.option("--unix-socket", type=str, default="", help="bv-vectordb-server Unix domain socket path"),
    ]
    index_prefix: Annotated[
        str,
        click.option("--index-prefix", type=str, default="/tmp/bv_vdb_index", help="Index file prefix"),
    ]
    lib_path: Annotated[
        str,
        click.option("--lib-path", type=str, default="", help="Path to libbv_vectordb.so for direct C99 ABI mode"),
    ]
    mode: Annotated[
        str,
        click.option(
            "--mode",
            type=click.Choice(["graph_rabitq4", "exact", "rabitq4", "rabitq1"], case_sensitive=False),
            default="graph_rabitq4",
            show_default=True,
            help="ByteVerity VectorDB index/search mode.",
        ),
    ]
    ef_search: Annotated[
        int | None,
        click.option("--ef-search", type=int, default=None, help="Graph-RaBitQ4 ef_search (defaults by mode)"),
    ]
    nprobe: Annotated[
        int | None,
        click.option("--nprobe", type=int, default=None, help="IVF nprobe (defaults by mode)"),
    ]
    rerank_k: Annotated[
        int | None,
        click.option(
            "--rerank-k",
            type=int,
            default=None,
            help="Tier-2 FP32 rerank candidate count (0 disables rerank; defaults by mode)",
        ),
    ]
    graph_m: Annotated[
        int | None,
        click.option("--graph-m", type=int, default=None, help="Graph out-degree M (0 = auto)"),
    ]
    graph_ef_c: Annotated[
        int | None,
        click.option("--graph-ef-c", type=int, default=None, help="Graph construction ef_c"),
    ]
    num_threads: Annotated[
        int,
        click.option("--num-threads", type=int, default=0, help="Worker thread count (0 = auto)"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(ByteVerityTypedDict)
def ByteVerity(**parameters: Unpack[ByteVerityTypedDict]) -> None:
    """Run VectorDBBench against ByteVerity VectorDB v0.3."""
    mode = parameters["mode"].lower()
    if mode == "exact":
        case_config = ByteVerityExactConfig()
    elif mode == "rabitq4":
        overrides = {k: parameters[k] for k in ("nprobe", "rerank_k") if parameters[k] is not None}
        case_config = ByteVerityRaBitQ4Config(**overrides)
    elif mode == "rabitq1":
        overrides = {k: parameters[k] for k in ("nprobe", "rerank_k") if parameters[k] is not None}
        case_config = ByteVerityRaBitQ1Config(**overrides)
    else:
        overrides = {
            k: parameters[k]
            for k in ("ef_search", "nprobe", "rerank_k", "graph_m", "graph_ef_c")
            if parameters[k] is not None
        }
        case_config = ByteVerityGraphRaBitQ4Config(**overrides)

    run(
        db=DB.ByteVerity,
        db_config=ByteVerityConfig(
            db_label=parameters["db_label"],
            host=parameters["host"],
            port=parameters["port"],
            unix_socket=parameters["unix_socket"],
            index_prefix=parameters["index_prefix"],
            num_threads=parameters["num_threads"],
            lib_path=parameters["lib_path"],
        ),
        db_case_config=case_config,
        **parameters,
    )
