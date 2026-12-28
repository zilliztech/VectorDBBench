unittest:
	PYTHONPATH=`pwd` python3 -m pytest tests/test_dataset.py::TestDataSet::test_download_small tests/test_seekdb_config.py tests/test_seekdb_client.py tests/test_clickhouse_client.py tests/test_clickhouse_config.py tests/test_clickhouse_cli.py tests/test_filtered_fixture_case.py tests/test_oss_opensearch_fts.py tests/test_fts_cli_user_control.py -svv

format:
	PYTHONPATH=`pwd` python3 -m black vectordb_bench
	PYTHONPATH=`pwd` python3 -m ruff check vectordb_bench --fix

lint:
	PYTHONPATH=`pwd` python3 -m black vectordb_bench --check
	PYTHONPATH=`pwd` python3 -m ruff check vectordb_bench
