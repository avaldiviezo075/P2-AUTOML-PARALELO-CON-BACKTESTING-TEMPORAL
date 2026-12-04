import os
import sys

import pytest
import yaml

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RAIZ)


@pytest.fixture
def cfg():
    """config/config.yaml real del proyecto (las pruebas usan sus politicas y umbrales)."""
    with open(os.path.join(RAIZ, "config", "config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
