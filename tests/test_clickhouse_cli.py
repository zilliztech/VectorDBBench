from unittest.mock import patch

from click.testing import CliRunner

from vectordb_bench.backend.clients.clickhouse import cli as clickhouse_cli
from vectordb_bench.backend.clients.clickhouse.config import ClickhouseConfig


def client_kwargs(args: list[str], password: list[str] | None = None) -> dict:
    """What the Clickhouse client will receive from `get_client(**db_config)`."""
    password = ["--password", "pw"] if password is None else password
    with patch.object(clickhouse_cli, "run") as run:
        result = CliRunner().invoke(
            clickhouse_cli.Clickhouse,
            ["--host", "localhost", *password, "--m", "16", "--ef-construction", "128", *args],
        )
    assert result.exit_code == 0, repr(result.exception)
    run.assert_called_once()
    return run.call_args.kwargs["db_config"].to_dict()


def test_ssl_off_by_default():
    config = client_kwargs([])
    assert config["secure"] is False
    assert "ca_cert" not in config


def test_ssl_flag_enables_secure():
    assert client_kwargs(["--ssl"])["secure"] is True


def test_no_ssl_flag():
    assert client_kwargs(["--no-ssl"])["secure"] is False


def test_ca_certs_passed_to_client():
    config = client_kwargs(["--ssl", "--ssl-ca-certs", "/etc/ssl/ch-ca.pem"])
    assert config["secure"] is True
    assert config["ca_cert"] == "/etc/ssl/ch-ca.pem"


def test_password_is_optional():
    assert client_kwargs([], password=[])["password"] == ""


def test_empty_password_from_web_ui():
    # The web UI drops optional fields left blank and sends "" for a cleared input.
    assert ClickhouseConfig(db_label="ch", host="localhost").to_dict()["password"] == ""
    assert ClickhouseConfig(db_label="ch", host="localhost", password="").to_dict()["password"] == ""
