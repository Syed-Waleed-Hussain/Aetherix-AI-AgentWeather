import pytest


@pytest.fixture(autouse=True)
def offline_public_feed(monkeypatch):
    """Dashboard tests must never depend on the deployed feed."""
    monkeypatch.setenv("AETHERIX_FEED_URL", "off")
