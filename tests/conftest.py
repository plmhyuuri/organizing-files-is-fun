import sys
from pathlib import Path

import pytest

# Make the project modules importable when running pytest from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main


SAMPLE_RULES = {
    "SAT": ["sat ", "sat_", "collegeboard", "bluebook"],
    "IELTS": ["ielts", "reading passage 1"],
    "School": ["khối 10", "học kì", "chki", "ck1", "10a2"],
    "Others": ["vinfocus"],
}


@pytest.fixture()
def sample_rules(monkeypatch):
    monkeypatch.setattr(main, "RULES", {k: list(v) for k, v in SAMPLE_RULES.items()})
    return main.RULES
