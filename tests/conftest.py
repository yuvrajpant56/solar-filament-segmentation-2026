import pytest

@pytest.fixture(autouse=True)
def disable_external_tracking(monkeypatch):
    monkeypatch.setenv('WANDB_MODE','disabled')
    monkeypatch.delenv('WANDB_API_KEY',raising=False)
