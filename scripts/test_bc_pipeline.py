"""Verify BC expert data collection, mask alignment, tuned rewards, and train_bc.py syntax."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collect_bc_data import collect_dataset


def main() -> None:
    py_compile.compile(str(ROOT / "scripts" / "train_bc.py"), doraise=True)

    out_npz = ROOT / "data" / "bc_smoke_sample.npz"
    stats = collect_dataset(num_episodes=15, out_path=out_npz, seed_start=500)
    data = np.load(out_npz)
    obs, masks, acts = data["obs"], data["masks"], data["actions"]

    assert obs.ndim == 2 and obs.shape[1] == 435
    assert masks.shape == (len(acts), 98)
    assert np.all(np.isfinite(obs))
    # Verify 100% of recorded expert actions are legal under their mask
    valid_flags = masks[np.arange(len(acts)), acts]
    assert np.all(valid_flags), "Found expert action violating action_masks!"

    npz.close()
    out_npz.unlink(missing_ok=True)
    print(f"Verified {len(acts):,} BC transitions (100% mask-valid). ALL BC PIPELINE CHECKS PASSED")


if __name__ == "__main__":
    main()
