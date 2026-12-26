from typing import Annotated, Unpack

import click

from vectordb_bench.backend.clients import DB
from vectordb_bench.cli.cli import (
    CommonTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)

DBTYPE = DB.YellowPhoenixOne


class YellowPhoenixOneTypedDict(CommonTypedDict):
    engine_bin: Annotated[
        str,
        click.option("--engine-bin", type=str, required=True, help="path to glove_engine binary"),
    ]
    builder_bin: Annotated[
        str,
        click.option("--builder-bin", type=str, required=True, help="path to pq_vamana binary"),
    ]
    fit_prep: Annotated[
        str,
        click.option("--fit-prep", type=str, required=True, help="path to fit_prep.py"),
    ]
    workdir: Annotated[
        str,
        click.option("--workdir", type=str, required=True, help="root dir for per-collection data"),
    ]
    coloc_bin: Annotated[
        str,
        click.option("--coloc-bin", type=str, default="", help="path to coloc_build (per-edge coloc fold; enables --coloc)"),
    ]
    coloc: Annotated[
        bool,
        click.option(
            "--coloc/--no-coloc",
            default=False,
            help="enable per-edge colocation (helps single-core; hurts 768-d multi-core bandwidth)",
        ),
    ]
    ef: Annotated[
        int,
        click.option("--ef", type=int, default=5120, help="search effort (the recall dial)"),
    ]
    r: Annotated[
        int,
        click.option("--R", type=int, default=32, help="graph degree (champion recipe)"),
    ]
    l: Annotated[
        int,
        click.option("--L", type=int, default=400, help="build list size (champion recipe)"),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(YellowPhoenixOneTypedDict)
def YellowPhoenixOne(**parameters: Unpack[YellowPhoenixOneTypedDict]):
    from .config import YellowPhoenixOneConfig, YellowPhoenixOneIndexConfig

    run(
        db=DBTYPE,
        db_config=YellowPhoenixOneConfig(
            engine_bin=parameters["engine_bin"],
            builder_bin=parameters["builder_bin"],
            fit_prep=parameters["fit_prep"],
            workdir=parameters["workdir"],
            coloc_bin=parameters["coloc_bin"],
            coloc=parameters["coloc"] or bool(parameters["coloc_bin"]),
        ),
        db_case_config=YellowPhoenixOneIndexConfig(
            ef=parameters["ef"],
            R=parameters["r"],
            L=parameters["l"],
        ),
        **parameters,
    )
