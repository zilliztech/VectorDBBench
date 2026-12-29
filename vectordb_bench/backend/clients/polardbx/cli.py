from typing import Annotated, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .config import DEFAULT_HNSW_CACHE_BYTES, MAX_HNSW_CACHE_BYTES


class PolarDBXTypedDict(CommonTypedDict):
    username: Annotated[
        str,
        click.option(
            "--username",
            type=str,
            help="Username",
            default="root",
        ),
    ]
    password: Annotated[
        str,
        click.option(
            "--password",
            type=str,
            help="Password",
            default="",
        ),
    ]
    host: Annotated[
        str,
        click.option(
            "--host",
            type=str,
            help="Db host",
            default="127.0.0.1",
        ),
    ]
    port: Annotated[
        int,
        click.option(
            "--port",
            type=int,
            default=3001,
            help="Db Port",
        ),
    ]
    database: Annotated[
        str,
        click.option(
            "--database",
            type=str,
            help="Database name",
            default="vectordbbench",
        ),
    ]
    unix_socket: Annotated[
        str,
        click.option(
            "--unix-socket",
            type=str,
            help="Unix socket path (overrides host/port if set)",
            default="",
        ),
    ]
    ssl: Annotated[
        bool,
        click.option(
            "--ssl/--no-ssl",
            type=bool,
            default=False,
            show_default=True,
            help="Enable or disable TLS for the MySQL connection.",
        ),
    ]


class PolarDBXHNSWTypedDict(PolarDBXTypedDict):
    m: Annotated[
        int,
        click.option(
            "--m",
            type=click.IntRange(3, 127),
            help="M parameter in HNSW (max degree per node)",
            default=16,
            show_default=True,
        ),
    ]
    ef_construction: Annotated[
        int,
        click.option(
            "--ef-construction",
            type=click.IntRange(5, 1000),
            help="ef_construction for HNSW graph building (higher = better recall, slower build)",
            default=200,
            show_default=True,
        ),
    ]
    ef_search: Annotated[
        int,
        click.option(
            "--ef-search",
            type=click.IntRange(1, 10000),
            help="ef_search for HNSW queries (higher = better recall, lower QPS)",
            default=64,
            show_default=True,
        ),
    ]
    insert_workers: Annotated[
        int,
        click.option(
            "--insert-workers",
            type=click.IntRange(1, 64),
            help="Concurrent insert threads (--load-concurrency falls back to 1 for PolarDBX; use this option)",
            default=1,
            show_default=True,
        ),
    ]
    post_load_index: Annotated[
        bool | None,
        click.option(
            "--post-load-index/--create-index-before-load",
            type=bool,
            help=(
                "Create index after loading or inline before loading "
                "(defaults to post-load for Performance and inline for Capacity/Streaming)."
            ),
            default=None,
        ),
    ]
    hnsw_cache_size: Annotated[
        int,
        click.option(
            "--hnsw-cache-size",
            type=click.IntRange(1048576, MAX_HNSW_CACHE_BYTES),
            default=DEFAULT_HNSW_CACHE_BYTES,
            show_default=True,
            help="Graph cache size in bytes (fixed default: 3 GiB); not scaled automatically to the dataset.",
        ),
    ]
    ddl_threads: Annotated[
        int | None,
        click.option(
            "--ddl-threads",
            type=click.IntRange(1, 64),
            default=None,
            help="SESSION vidx_ddl_threads; use the DN setting when omitted.",
        ),
    ]
    ddl_buffer_size: Annotated[
        int | None,
        click.option(
            "--ddl-buffer-size",
            type=click.IntRange(1048576, 2**64 - 1),
            default=None,
            help="SESSION vidx_hnsw_ddl_buffer_size in bytes (DN only); defaults to the effective graph cache limit.",
        ),
    ]
    partitions: Annotated[
        int | None,
        click.option(
            "--partitions",
            type=click.IntRange(1, 4096),
            default=None,
            help="Number of HASH(id) partitions on PolarDB-X Enterprise CN nodes (ignored on Standard DN).",
        ),
    ]
    wait_timeout: Annotated[
        int,
        click.option(
            "--wait-timeout",
            type=click.IntRange(1, 31536000),
            default=600,
            show_default=True,
            help="Total timeout in seconds for draining the apply backlog.",
        ),
    ]
    preload: Annotated[
        bool,
        click.option(
            "--preload/--no-preload",
            default=False,
            show_default=True,
            help="Preload the graph cache after loading; include its duration in optimize.",
        ),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(PolarDBXHNSWTypedDict)
def PolarDBXHNSW(
    **parameters: Unpack[PolarDBXHNSWTypedDict],
):
    """Run VectorDBBench against PolarDB-X with an HNSW index."""
    from .config import PolarDBXConfig, PolarDBXHNSWConfig

    post_load_index = parameters["post_load_index"]
    if post_load_index is None:
        case_type = parameters["case_type"]
        post_load_index = not case_type.startswith(("Capacity", "Streaming"))

    run(
        db=DB.PolarDBX,
        db_config=PolarDBXConfig(
            db_label=parameters["db_label"],
            user_name=parameters["username"],
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            database=parameters["database"],
            unix_socket=parameters["unix_socket"] or None,
            ssl=parameters["ssl"],
        ),
        db_case_config=PolarDBXHNSWConfig(
            M=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            insert_workers=parameters["insert_workers"],
            post_load_index=post_load_index,
            hnsw_cache_size=parameters["hnsw_cache_size"],
            ddl_threads=parameters["ddl_threads"],
            ddl_buffer_size=parameters["ddl_buffer_size"],
            partitions=parameters["partitions"],
            wait_timeout=parameters["wait_timeout"],
            preload=parameters["preload"],
        ),
        **parameters,
    )
