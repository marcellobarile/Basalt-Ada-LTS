"""Unit tests for tools/release_bench.py."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release_bench as rb  # noqa: E402


def _doc(version: str, commit: str, pp16k: float, conv: float, accept: float = 82.0,
         power: str = "220 W", gpu: str = "NVIDIA GeForce RTX 4070 SUPER", args: str = "--kv int8",
         lossy: list[str] | None = None) -> dict:
    return {
        "engine_version": version,
        "commit": commit,
        "power_limit": power,
        "driver": "580.00",
        "gpus": [{"name": gpu}],
        "model": r"C:\models\Qwen4-35B-A3B-MXFP8.basalt",
        "engine_args": args,
        "lossy": lossy or [],
        "summary": [
            {"test": "pp16384", "tok_s_mean": pp16k, "tok_s_stddev": 0.0},
            {"test": "tg conv", "tok_s_mean": conv, "tok_s_stddev": 0.0,
             "accept_pct_mean": accept, "draft_len_mean": 5.2},
        ],
    }


class ReleaseBenchTest(unittest.TestCase):
    def test_abba_within_threshold_passes(self) -> None:
        base = [_doc("v0.5.0-mb.2", "8541297", 1000.0, 120.0, 82.0),
                _doc("v0.5.0-mb.2", "8541297", 1020.0, 118.0, 81.6)]
        cand = [_doc("v0.5.0-mb.3", "1b935f1", 1005.0, 121.0, 82.1),
                _doc("v0.5.0-mb.3", "1b935f1", 995.0, 119.0, 81.9)]
        rows = rb.compare_docs(base, cand, max_drop_pct=3.0, max_accept_drop_pp=2.0)
        self.assertEqual(len(rows), 2)
        self.assertFalse(any(r.speed_regressed or r.accept_regressed for r in rows))
        md = rb.render_markdown(base, cand, rows, rb.check_metadata(base, cand), run_order="A1, B1, B2, A2")
        self.assertIn("| `pp16384` | 1010.0 | 1000.0 | -1.0% | - | OK |", md)
        self.assertIn("Per-run measurements (t/s):", md)
        self.assertNotIn("Warnings:", md)

    def test_speed_regression_flags_failure(self) -> None:
        base = [_doc("v0.5.0-mb.2", "8541297", 1000.0, 120.0)]
        cand = [_doc("v0.5.0-mb.3", "1b935f1", 940.0, 120.0)]
        rows = rb.compare_docs(base, cand, max_drop_pct=3.0)
        self.assertTrue(rows[0].speed_regressed)
        self.assertFalse(rows[1].speed_regressed)

    def test_accept_drop_flags_failure(self) -> None:
        base = [_doc("v0.5.0-mb.2", "8541297", 1000.0, 120.0, accept=82.0)]
        cand = [_doc("v0.5.0-mb.3", "1b935f1", 1000.0, 120.0, accept=78.5)]
        rows = rb.compare_docs(base, cand, max_drop_pct=3.0, max_accept_drop_pp=2.0)
        self.assertTrue(rows[1].accept_regressed)

    def test_metadata_warnings_detected(self) -> None:
        base = [_doc("v0.5.0-mb.2", "8541297", 1000.0, 120.0, power="220 W", args="--kv int8 --draft-log /tmp/a/draft.log")]
        same = [_doc("v0.5.0-mb.3", "1b935f1", 1000.0, 120.0, power="220 W", args="--kv int8 --draft-log /tmp/b/draft.log")]
        self.assertEqual(rb.check_metadata(base, same), [])
        cand = [_doc("v0.5.0-mb.3", "1b935f1", 1000.0, 120.0, power="200 W", args="--kv fp16", lossy=["--route-prior"])]
        warnings = rb.check_metadata(base, cand)
        self.assertTrue(any("power limit mismatch" in w for w in warnings))
        self.assertTrue(any("engine_args differ" in w for w in warnings))
        self.assertTrue(any("lossy flags" in w for w in warnings))

    def test_cli_compare_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            b_path = p / "base.json"
            c_ok = p / "cand_ok.json"
            c_bad = p / "cand_bad.json"
            b_path.write_text(json.dumps(_doc("v1", "aaaaaaa", 1000.0, 100.0)), encoding="utf-8")
            c_ok.write_text(json.dumps(_doc("v2", "bbbbbbb", 990.0, 101.0)), encoding="utf-8")
            c_bad.write_text(json.dumps(_doc("v2", "bbbbbbb", 900.0, 101.0)), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = rb.main(["compare", "--baseline", str(b_path), "--candidate", str(c_ok)])
            self.assertEqual(rc_ok, 0)
            self.assertIn("OK", buf.getvalue())
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_bad = rb.main(["compare", "--baseline", str(b_path), "--candidate", str(c_bad)])
            self.assertEqual(rc_bad, 1)
            self.assertIn("REGRESSION", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
