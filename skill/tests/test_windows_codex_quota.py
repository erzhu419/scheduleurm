"""Offline tests shared by CPython on Windows and Linux."""

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from skill.scheduler_windows.codex_quota import probe_account
from skill.scheduler_state.processes import pid_alive


_FAKE = r"""
import json, os, sys, time
from pathlib import Path

mode = sys.argv[1]
home = Path(os.environ["CODEX_HOME"])
assert home == Path(__file__).parent.resolve()
assert sys.argv[2:4] == ["app-server", "--stdio"]
(home / "pid").write_text(str(os.getpid()))
if mode == "hang":
    time.sleep(30)
sys.stderr.write("private" * 30000)
sys.stderr.flush()
def receive():
    row = json.loads(sys.stdin.readline())
    with (home / "methods").open("a") as out:
        print(row["method"], file=out)
    return row

init = receive()
if mode == "reject":
    print(json.dumps({"id": init["id"], "error": {"message": "private"}}), flush=True)
    sys.stdin.read()
    sys.exit(1)
print(json.dumps({"id": init["id"], "result": {}}), flush=True)
assert "id" not in receive()
query = receive()
assert query["params"] == {"excludeResetCreditDetails": False}
for i in range(2000):
    print(json.dumps({"method": "notification", "params": {"n": i}}))
limits = {
    "primary": {"usedPercent": 31, "resetsAt": 901},
    "secondary": {"usedPercent": 58, "resetsAt": 902},
    "credits": {"balance": "9.25"},
}
if mode == "invalid":
    limits["primary"]["usedPercent"] = "NaN"
print(json.dumps({"id": query["id"], "result": {
    "accountId": "private", "ordinaryUsageAllowed": False, "rateLimits": limits,
    "rateLimitResetCredits": {"credits": [{"id": "private", "status": "available", "expiresAt": 903}]}
}}), flush=True)
time.sleep(30)
"""


class NativeQuotaTests(unittest.TestCase):
    def run_probe(self, mode, timeout=5):
        tmp = tempfile.TemporaryDirectory(prefix="quota tests ")
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        script = home / "fake cli.py"
        script.write_text(_FAKE, encoding="utf-8")
        snap = probe_account("fixture", home, [sys.executable, str(script), mode], timeout=timeout)
        self.assertEqual(snap["alias"], "fixture")
        self.assertEqual(snap["codex_home"], str(home))
        self.assertNotIn("private", json.dumps(snap))
        self.assertFalse(pid_alive(int((home / "pid").read_text())))
        methods = home / "methods"
        return snap, methods.read_text().splitlines() if methods.exists() else []

    def test_native_quota_handshake_notifications_and_filtering(self):
        snap, methods = self.run_probe("success")
        self.assertEqual(methods, ["initialize", "initialized", "account/rateLimits/read"])
        self.assertIsNone(snap["error"])
        self.assertEqual(snap["primary_used_pct"], 31)
        self.assertEqual(snap["secondary_used_pct"], 58)
        self.assertEqual(snap["primary_resets_at"], 901)
        self.assertEqual(snap["secondary_resets_at"], 902)
        self.assertIs(snap["ordinary_usage_allowed"], False)
        self.assertEqual(snap["credits_balance"], 9.25)
        self.assertEqual(snap["reset_credits"], [{"status": "available", "expires_at": 903}])

    def test_native_quota_failed_handshake_or_invalid_limits(self):
        snap, methods = self.run_probe("reject")
        self.assertEqual(methods, ["initialize"])
        self.assertTrue(snap["error"])
        snap, _ = self.run_probe("invalid")
        self.assertTrue(snap["error"])
        self.assertIsNone(snap["primary_used_pct"])

    def test_native_quota_timeout_reaps_only_its_probe(self):
        start = time.monotonic()
        snap, _ = self.run_probe("hang", timeout=1)
        self.assertIn("timed out", snap["error"])
        self.assertLess(time.monotonic() - start, 5)
