"""Registers the ``cpu`` marker for the CVE-trial tests, as competition/patchproof/tests/conftest.py does."""


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu: CPU-only test (no GPU required)")
