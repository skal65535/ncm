from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_train_cnndm_clean_ste_can_be_disabled():
    """Finding #6: scripts/train_cnndm.py --clean-ste must support --no-clean-ste."""
    import scripts.train_cnndm as train_cnndm

    captured = {}

    def fake_stage1(args):
        captured["clean_ste"] = args.clean_ste

    with patch.object(train_cnndm, "cmd_stage1", side_effect=fake_stage1):
        with patch.object(sys, "argv", ["train_cnndm.py", "stage1", "--variant", "baseline"]):
            train_cnndm.main()
        assert captured["clean_ste"] is True

        captured.clear()
        with patch.object(
            sys, "argv", ["train_cnndm.py", "stage1", "--variant", "baseline", "--no-clean-ste"]
        ):
            train_cnndm.main()
        assert captured["clean_ste"] is False
