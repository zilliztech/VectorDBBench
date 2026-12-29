from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from ..api import IndexType
from .config import MatrixDBIndexConfig


class MatrixDBTypedDict(TypedDict):
    uri: Annotated[
        str,
        click.option("--uri", type=str, default="http://127.0.0.1:7070", help="MatrixDB server HTTP/HTTPS URI"),
    ]
    api_key: Annotated[
        str,
        click.option("--api-key", type=str, default="", help="Optional Bearer API key for MatrixDB"),
    ]
    verify_tls: Annotated[
        bool,
        click.option(
            "--verify-tls/--no-verify-tls",
            is_flag=True,
            default=True,
            show_default=True,
            help="Verify HTTPS certificates when connecting to MatrixDB over TLS",
        ),
    ]
    timeout: Annotated[
        int,
        click.option("--timeout", type=int, default=300, show_default=True, help="HTTP request timeout in seconds"),
    ]
    table_name: Annotated[
        str,
        click.option("--table-name", type=str, default="", help="Optional MatrixDB table name override"),
    ]
    index_type: Annotated[
        str,
        click.option(
            "--index-type",
            type=click.Choice([IndexType.GPU_IVF_FLAT.value, IndexType.GPU_BRUTE_FORCE.value], case_sensitive=False),
            default=IndexType.GPU_IVF_FLAT.value,
            show_default=True,
            help="MatrixDB GPU index type",
        ),
    ]
    quant: Annotated[
        str,
        click.option(
            "--quant",
            type=click.Choice(["fp16", "int8"], case_sensitive=False),
            default="fp16",
            show_default=True,
            help="VRAM vector quantization format",
        ),
    ]
    nlist: Annotated[
        int | None,
        click.option("--nlist", type=int, default=None, help="IVF-Flat cluster count (auto if omitted)"),
    ]
    nprobe: Annotated[
        int,
        click.option(
            "--nprobe", type=int, default=64, show_default=True, help="IVF clusters probed per query (0=exact)"
        ),
    ]
    total_rows: Annotated[
        int | None,
        click.option(
            "--total-rows",
            type=int,
            default=None,
            help="Optional exact row count to pre-reserve GPU VRAM during chunked ingest",
        ),
    ]


class MatrixDBCLITypedDict(CommonTypedDict, MatrixDBTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(MatrixDBCLITypedDict)
def MatrixDB(**parameters: Unpack[MatrixDBCLITypedDict]):
    """Run a VectorDBBench benchmark against a GPU-backed MatrixDB server."""
    from .config import MatrixDBConfig

    index_type = IndexType(parameters["index_type"].upper())
    run(
        db=DB.MatrixDB,
        db_config=MatrixDBConfig(
            db_label=parameters["db_label"],
            uri=parameters["uri"],
            api_key=SecretStr(parameters["api_key"] or ""),
            verify_tls=parameters["verify_tls"],
            timeout=parameters["timeout"],
            table_name=parameters["table_name"],
        ),
        db_case_config=MatrixDBIndexConfig(
            metric_type=None,
            index=index_type,
            quant=parameters["quant"].lower(),
            nlist=parameters["nlist"],
            nprobe=parameters["nprobe"],
            total_rows=parameters["total_rows"],
        ),
        **parameters,
    )
