from unittest.mock import patch

from click.testing import CliRunner
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import IndexType
from vectordb_bench.backend.clients.matrixdb import cli as matrixdb_cli
from vectordb_bench.backend.clients.matrixdb.config import MatrixDBConfig, MatrixDBIndexConfig


def run_cli(args: list[str]) -> dict:
    with patch.object(matrixdb_cli, "run") as mock_run:
        result = CliRunner().invoke(matrixdb_cli.MatrixDB, args)
    assert result.exit_code == 0, repr(result.exception)
    mock_run.assert_called_once()
    return mock_run.call_args.kwargs


def test_defaults() -> None:
    kwargs = run_cli([])
    assert kwargs["db"] is DB.MatrixDB
    cfg = kwargs["db_config"]
    case_cfg = kwargs["db_case_config"]
    assert isinstance(cfg, MatrixDBConfig)
    assert isinstance(case_cfg, MatrixDBIndexConfig)
    assert cfg.uri == "http://127.0.0.1:7070"
    assert isinstance(cfg.api_key, SecretStr)
    assert cfg.api_key.get_secret_value() == ""
    assert cfg.verify_tls is True
    assert case_cfg.index == IndexType.GPU_IVF_FLAT
    assert case_cfg.quant == "fp16"
    assert case_cfg.nprobe == 64


def test_custom_gpu_ivf_and_int8_flags() -> None:
    kwargs = run_cli([
        "--uri",
        "https://127.0.0.1:8443",
        "--no-verify-tls",
        "--api-key",
        "tok-123",
        "--table-name",
        "cohere_10m",
        "--index-type",
        "GPU_IVF_FLAT",
        "--quant",
        "int8",
        "--nlist",
        "4096",
        "--nprobe",
        "96",
        "--total-rows",
        "10000000",
    ])
    cfg = kwargs["db_config"]
    case_cfg = kwargs["db_case_config"]
    assert cfg.to_dict()["uri"] == "https://127.0.0.1:8443"
    assert cfg.verify_tls is False
    assert cfg.to_dict()["api_key"] == "tok-123"
    assert cfg.table_name == "cohere_10m"
    assert case_cfg.quant == "int8"
    assert case_cfg.nlist == 4096
    assert case_cfg.nprobe == 96
    assert case_cfg.total_rows == 10_000_000


def test_brute_force_mode() -> None:
    kwargs = run_cli(["--index-type", "GPU_BRUTE_FORCE", "--nprobe", "64"])
    case_cfg = kwargs["db_case_config"]
    assert case_cfg.index == IndexType.GPU_BRUTE_FORCE
    assert case_cfg.search_param()["nprobe"] == 0
