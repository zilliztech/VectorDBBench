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
        int,
        click.option("--ef-search", type=int, default=64, help="Graph-RaBitQ4 ef_search"),
    ]
    nprobe: Annotated[
        int,
        click.option("--nprobe", type=int, default=64, help="IVF nprobe"),
    ]
    rerank_k: Annotated[
        int,
        click.option("--rerank-k", type=int, default=64, help="Tier-2 FP32 rerank candidate count"),
    ]
    graph_m: Annotated[
        int,
        click.option("--graph-m", type=int, default=0, help="Graph out-degree M (0 = auto)"),
    ]
    graph_ef_c: Annotated[
        int,
        click.option("--graph-ef-c", type=int, default=96, help="Graph construction ef_c"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(ByteVerityTypedDict)
def ByteVerity(**parameters: Unpack[ByteVerityTypedDict]) -> None:
    """Run VectorDBBench against ByteVerity VectorDB v0.3."""
    mode = parameters["mode"].lower()
    if mode == "exact":
        case_config = ByteVerityExactConfig()
    elif mode == "rabitq4":
        case_config = ByteVerityRaBitQ4Config(nprobe=parameters["nprobe"], rerank_k=parameters["rerank_k"])
    elif mode == "rabitq1":
        case_config = ByteVerityRaBitQ1Config(nprobe=parameters["nprobe"], rerank_k=parameters["rerank_k"])
    else:
        case_config = ByteVerityGraphRaBitQ4Config(
            ef_search=parameters["ef_search"],
            nprobe=parameters["nprobe"],
            rerank_k=parameters["rerank_k"],
            graph_m=parameters["graph_m"],
            graph_ef_c=parameters["graph_ef_c"],
        )

    run(
        db=DB.ByteVerity,
        db_config=ByteVerityConfig(
            db_label=parameters["db_label"],
            host=parameters["host"],
            port=parameters["port"],
            unix_socket=parameters["unix_socket"],
            index_prefix=parameters["index_prefix"],
            lib_path=parameters["lib_path"],
        ),
        db_case_config=case_config,
        **parameters,
    )
