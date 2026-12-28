"""Unit & integration tests for spotless (zero GPU, zero /dev/uinput required)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from spotless.cli import run_doctor
from spotless.config import SpotlessConfig
from spotless.daemon import daemon_request, run_daemon
from spotless.mcp_server import build_tool_specs
from spotless.registry import load_registry


class SpotlessHostTests(unittest.TestCase):
    def test_zero_heavy_imports_at_top_level(self) -> None:
        code = (
            "import sys, spotless, spotless.contracts, spotless.registry, spotless.mcp_server; "
            "bad = [m for m in ('torch', 'transformers', 'wayland') if m in sys.modules]; "
            "assert not bad, f'heavy modules imported: {bad}'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_plugin_isolation_modes(self) -> None:
        # 1. arms-only
        r_arms = load_registry(SpotlessConfig(plugins=["arms"], dry_run=True))
        self.assertEqual(r_arms.loaded_names, ["arms"])
        t_arms = build_tool_specs(r_arms)
        self.assertIn("spotless_locate", t_arms)
        self.assertNotIn("spotless_reason", t_arms)
        self.assertNotIn("spotless_step", t_arms)

        # 2. latent-only
        r_lat = load_registry(SpotlessConfig(plugins=["latent"], dry_run=True))
        self.assertEqual(r_lat.loaded_names, ["latent"])
        t_lat = build_tool_specs(r_lat)
        self.assertIn("spotless_reason", t_lat)
        self.assertNotIn("spotless_locate", t_lat)
        self.assertNotIn("spotless_step", t_lat)

        # 3. arms + latent
        r_both = load_registry(SpotlessConfig(plugins=["arms", "latent"], dry_run=True))
        self.assertEqual(r_both.loaded_names, ["arms", "latent"])
        t_both = build_tool_specs(r_both)
        self.assertIn("spotless_locate", t_both)
        self.assertIn("spotless_reason", t_both)
        self.assertIn("spotless_step", t_both)

    def test_dry_run_guard_refuses_live_actuation(self) -> None:
        reg = load_registry(SpotlessConfig(plugins=["arms"], dry_run=True))
        tools = build_tool_specs(reg)
        ok_res = tools["spotless_act"](10.0, 20.0, "click", True)
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["dry_run"])

        refused = tools["spotless_act"](10.0, 20.0, "click", False)
        self.assertFalse(refused["ok"])
        self.assertTrue(refused["refused"])

    def test_memory_and_step_roundtrip(self) -> None:
        reg = load_registry(SpotlessConfig(plugins=["arms", "latent"], dry_run=True))
        tools = build_tool_specs(reg)
        u1 = tools["spotless_memory_update"]([1.0, 0.0, 0.5])
        self.assertTrue(u1["ok"])
        self.assertEqual(u1["steps"], 1)
        rst = tools["spotless_memory_reset"]()
        self.assertTrue(rst["ok"])
        self.assertEqual(rst["steps"], 0)
        step = tools["spotless_step"]("find close button", "red X button")
        self.assertTrue(step["ok"])
        self.assertTrue(step["swap_to_reason"]["zero_reload"])

    def test_warm_unix_socket_daemon_ipc_and_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sock = str(Path(td) / "spotless.sock")
            cfg = SpotlessConfig(plugins=["arms", "latent"], dry_run=True, socket_path=sock)
            stop = {"stop": False}
            th = threading.Thread(target=run_daemon, args=(cfg, stop), daemon=True)
            th.start()
            for _ in range(30):
                if Path(sock).exists():
                    break
                time.sleep(0.05)
            self.assertTrue(Path(sock).exists())
            pong = daemon_request(sock, "ping")
            self.assertTrue(pong["pong"])
            st = daemon_request(sock, "status")
            self.assertEqual(st["loaded_plugins"], ["arms", "latent"])
            ref = daemon_request(sock, "act", {"x": 5, "y": 5, "dry_run": False})
            self.assertTrue(ref["refused"])
            stop["stop"] = True
            th.join(timeout=3.0)
            self.assertFalse(Path(sock).exists())

    def test_doctor_output(self) -> None:
        doc = run_doctor()
        self.assertIn("dual_transformers_venv_split", doc)
        self.assertIn("loaded_plugins", doc)
        self.assertTrue(doc["config"]["dry_run"])

    def test_worker_protocol_roundtrip_and_stderr_isolation(self) -> None:
        from spotless.worker_protocol import WorkerClient

        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "fake_worker.py"
            script.write_text(
                "import json, sys\n"
                "print('noisy banner to stdout', flush=True)\n"
                "for line in sys.stdin:\n"
                "    m = json.loads(line)\n"
                "    if m.get('cmd') == 'shutdown':\n"
                "        sys.stdout.write(json.dumps({'id': m['id'], 'result': {'ok': True}}) + '\\n'); sys.stdout.flush(); break\n"
                "    sys.stdout.write(json.dumps({'id': m['id'], 'result': {'ok': True, 'echo': m.get('cmd')}}) + '\\n'); sys.stdout.flush()\n",
                encoding="utf-8",
            )
            wc = WorkerClient(sys.executable, str(script))
            try:
                r = wc.call("ping")
                self.assertTrue(r["ok"])
                self.assertEqual(r["echo"], "ping")
            finally:
                wc.close()
            self.assertFalse(wc.is_alive())


if __name__ == "__main__":
    unittest.main()
