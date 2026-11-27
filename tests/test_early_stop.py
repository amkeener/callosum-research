"""Multi-bar early stop (B3 retrain: every bar must hold)."""
import pytest

pytest.importorskip("torch")
from callosum.train.loop import early_stop_met  # noqa: E402


def test_early_stop_all_bars():
    es = {"all": [{"file": "b_id_test", "accuracy": 0.672}, {"file": "b3_mascot_test", "accuracy": 0.95}]}
    assert not early_stop_met(es, {"b_id_test": 0.70, "b3_mascot_test": 0.94})
    assert early_stop_met(es, {"b_id_test": 0.70, "b3_mascot_test": 0.95})
    assert early_stop_met({"file": "a", "accuracy": 0.5}, {"a": 0.6})
    assert not early_stop_met(None, {"a": 1.0})
