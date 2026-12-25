from typing import Annotated, Unpack

import click

from ....cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from .config import DEFAULT_HNSW_LITE_PATH, HnswLiteConfig, HnswLiteIndexConfig


class HnswLiteTypedDict(CommonTypedDict):
    path: Annotated[
        str,
        click.option(
            "--path",
            type=str,
            default=DEFAULT_HNSW_LITE_PATH,
            show_default=True,
            help="Directory to store the hnsw-lite index.",
        ),
    ]
    m: Annotated[
        int,
        click.option("--m", type=int, default=16, show_default=True, help="HNSW graph M parameter."),
    ]
    ef_construction: Annotated[
        int,
        click.option(
            "--ef-construction",
            type=int,
            default=200,
            show_default=True,
            help="HNSW ef_construction build beam width.",
        ),
    ]
    ef_search: Annotated[
        int,
        click.option("--ef-search", type=int, default=100, show_default=True, help="HNSW ef_search query beam width."),
    ]
    quantize_type: Annotated[
        str,
        click.option(
            "--quantize-type",
            type=click.Choice(["none", "sq8", "f16", "rabitq4"], case_sensitive=False),
            default="none",
            show_default=True,
            help="Optional vector quantization codec.",
        ),
    ]
    rerank: Annotated[
        bool,
        click.option(
            "--rerank/--no-rerank",
            default=True,
            show_default=True,
            help="Re-rank quantized candidates using full-precision vectors.",
        ),
    ]
    use_mmap: Annotated[
        bool,
        click.option(
            "--use-mmap/--no-mmap",
            default=True,
            show_default=True,
            help="Use zero-copy v4 open_mmap() for unfiltered search (shares page cache across workers).",
        ),
    ]
    threads: Annotated[
        int,
        click.option("--threads", type=int, default=0, show_default=True, help="Build threads (0 = all CPU cores)."),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(HnswLiteTypedDict)
def HnswLite(**parameters: Unpack[HnswLiteTypedDict]):
    """Run embedded hnsw-lite benchmarks."""
    run(
        db=DB.HnswLite,
        db_config=HnswLiteConfig(
            db_label=parameters["db_label"],
            path=parameters["path"],
        ),
        db_case_config=HnswLiteIndexConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            quantize_type=parameters["quantize_type"].lower(),
            rerank=parameters["rerank"],
            use_mmap=parameters["use_mmap"],
            threads=parameters["threads"],
        ),
        **parameters,
    )
