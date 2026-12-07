from typing import Annotated, TypedDict, Unpack

import click
from pydantic import SecretStr

from ....cli.cli import (
    CommonTypedDict,
    HNSWFlavor2,
    cli,
    click_parameter_decorators_from_typed_dict,
    run,
)
from .. import DB
from .config import DragonflyHNSWConfig


class DragonflyTypedDict(TypedDict):
    host: Annotated[str, click.option("--host", type=str, help="Db host", required=True)]
    password: Annotated[str, click.option("--password", type=str, help="Db password")]
    port: Annotated[int, click.option("--port", type=int, default=6379, help="Db Port")]
    collection_name: Annotated[
        str,
        click.option(
            "--collection-name",
            type=str,
            default="vdbbench_dragonfly",
            show_default=True,
            help="Dragonfly search index name and key prefix",
        ),
    ]
    ssl: Annotated[
        bool,
        click.option(
            "--ssl/--no-ssl",
            is_flag=True,
            show_default=True,
            default=False,
            help="Enable or disable TLS for Dragonfly",
        ),
    ]
    request_timeout_s: Annotated[
        float,
        click.option(
            "--request-timeout-s",
            type=float,
            default=600.0,
            show_default=True,
            help="Socket timeout in seconds",
        ),
    ]


class DragonflyHNSWTypedDict(CommonTypedDict, DragonflyTypedDict, HNSWFlavor2): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(DragonflyHNSWTypedDict)
def Dragonfly(**parameters: Unpack[DragonflyHNSWTypedDict]):
    from .config import DragonflyConfig

    run(
        db=DB.Dragonfly,
        db_config=DragonflyConfig(
            db_label=parameters["db_label"],
            password=SecretStr(parameters["password"]) if parameters["password"] else None,
            host=SecretStr(parameters["host"]),
            port=parameters["port"],
            collection_name=parameters["collection_name"],
            ssl=parameters["ssl"],
            request_timeout_s=parameters["request_timeout_s"],
        ),
        db_case_config=DragonflyHNSWConfig(
            M=parameters["m"] if parameters["m"] is not None else 16,
            efConstruction=parameters["ef_construction"] if parameters["ef_construction"] is not None else 200,
            ef=parameters["ef_runtime"] if parameters["ef_runtime"] is not None else 10,
        ),
        **parameters,
    )
