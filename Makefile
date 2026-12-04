.PHONY: test integration_test lint format build

test:
	pytest --disable-socket --allow-unix-socket tests/unit_tests

integration_test:
	pytest tests/integration_tests

lint:
	ruff check langchain_clipcloud tests
	ruff format --check langchain_clipcloud tests
	mypy langchain_clipcloud

format:
	ruff format langchain_clipcloud tests
	ruff check --fix langchain_clipcloud tests

build:
	python -m build
