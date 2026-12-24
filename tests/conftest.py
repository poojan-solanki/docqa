"""Shared pytest setup: the `slow` marker (real Docling / GPU runs), skipped unless --runslow."""

import os

import pytest

os.environ.setdefault("WARM_MODELS", "0")  # API tests must not load GPU models at startup


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", help="also run tests marked @pytest.mark.slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs real models (Docling, embeddings); run with --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_sessionfinish(session, exitstatus):
    # Close the shared Postgres pool so its threads do not delay interpreter exit.
    from docqa import db

    db.pool.close()
