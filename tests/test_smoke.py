from pathlib import Path
from dr_ml2.smoke import run


def test_synthetic_cpu_pipeline(tmp_path):
    r = run(
        tmp_path / "smoke.json", Path(__file__).resolve().parents[1] / "configs/itune_locked.json"
    )
    assert r["device"] == "cpu" and r["complete_exams"] == 2
    assert r["tensor_shape"] == [3, 16, 16]
