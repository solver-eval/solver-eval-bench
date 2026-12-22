"""Sanity test for AutoOpt paired.py and promote.py statistical gatekeeper."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autoopt"))

import bench_core as bc  # noqa: E402
import paired  # noqa: E402
import promote  # noqa: E402


def test_paired_and_promote_workflow(tmp_path: Path):
    cand = tmp_path / "optimizer.py"
    champ = tmp_path / "champion.py"
    shutil.copyfile(ROOT / "autoopt" / "optimizer.py", champ)
    # Slightly different candidate (still valid)
    cand.write_text(
        (ROOT / "autoopt" / "optimizer.py").read_text(encoding="utf-8") + "\n# minor comment diff\n",
        encoding="utf-8",
    )
    terrains = bc.DEV_TERRAINS[:2]
    res = paired.compare(cand, champ, seeds=[0, 1], terrains=terrains, cache_path=tmp_path / ".paired_cache.json")
    assert res["n"] == 4
    assert res["viol_new"] == 0
    assert abs(res["diff"]) < 1e-9

    verdict = promote.decide_promotion(
        cand, champ, "noop_diff", "Identical logic should not promote",
        work_dir=tmp_path, base_seeds=2, extended_seeds=2, terrains=terrains,
    )
    assert verdict["verdict"] == "REJECTED"
    assert (tmp_path / "NOTEBOOK.md").exists()
    assert list((tmp_path / "rejected").glob("noop_diff_*.py"))
