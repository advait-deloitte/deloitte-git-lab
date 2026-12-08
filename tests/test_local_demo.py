from pathlib import Path

from tools.run_local_demo import run


def test_local_demo_runs_without_api_key():
    summary = run()

    assert summary["run_id"] == "local-demo"
    assert Path(summary["profile_path"]).exists()
    assert all(Path(path).exists() for path in summary["bronze_output_paths"])
    assert all(Path(path).exists() for path in summary["silver_output_paths"])
    assert all(Path(path).exists() for path in summary["gold_output_paths"])
    assert Path(summary["report_path"]).exists()
