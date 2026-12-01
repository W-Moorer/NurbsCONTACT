"""Exercise host routing and mutual exclusion without starting a solver."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from execution_site import REMOTE_ENGINES, local_recurdyn_slot, require_site
import timing


class ExecutionSiteTests(unittest.TestCase):
    def test_local_windows(self):
        with patch("sys.platform", "win32"):
            require_site("RecurDyn")
            for engine in REMOTE_ENGINES:
                with self.subTest(engine=engine), self.assertRaises(RuntimeError):
                    require_site(engine)

    def test_linux_host_and_kernel(self):
        for host, release, accept in [("1110server2", "generic", True),
                                      ("1110server1", "generic", False),
                                      ("1110server2", "microsoft-standard-WSL2", False)]:
            with (self.subTest(host=host, release=release), patch("sys.platform", "linux"),
                  patch("socket.gethostname", return_value=host),
                  patch("platform.release", return_value=release)):
                with self.assertRaises(RuntimeError):
                    require_site("RecurDyn")
                for engine in REMOTE_ENGINES:
                    if accept:
                        require_site(engine)
                    else:
                        with self.assertRaises(RuntimeError):
                            require_site(engine)

    def test_timing_rejects_stale_or_relabelled_commands_before_launch(self):
        for runs in [[{"name": "RecurDyn", "argv": ["unregistered"]}],
                     [{"name": "Drake", "argv": ["wsl"]}]]:
            with (self.subTest(runs=runs), tempfile.TemporaryDirectory() as folder,
                  patch("sys.platform", "win32"), patch("subprocess.run") as launch):
                spec = Path(folder) / "spec.json"
                out = Path(folder) / "results"
                spec.write_text(json.dumps({"runs": runs}))
                with self.assertRaises((RuntimeError, ValueError)):
                    timing.run(spec, out)
                launch.assert_not_called()
                self.assertFalse(out.exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows solver slot")
    def test_local_slot_interlocks_and_restores_affinity(self):
        import psutil
        with (tempfile.TemporaryDirectory() as folder,
              patch.dict(os.environ, {"LOCALAPPDATA": folder}),
              patch("psutil.process_iter", return_value=[])):
            original = psutil.Process().cpu_affinity()
            with local_recurdyn_slot():
                self.assertEqual(len(psutil.Process().cpu_affinity()), 1)
                with self.assertRaisesRegex(RuntimeError, "Another local"):
                    with local_recurdyn_slot():
                        self.fail("second local job entered")
            self.assertEqual(psutil.Process().cpu_affinity(), original)
            with local_recurdyn_slot():
                pass

    @unittest.skipUnless(sys.platform == "win32", "Windows solver slot")
    def test_existing_solver_blocks_new_controller(self):
        from types import SimpleNamespace
        active = SimpleNamespace(info={"name": "RDSolverRun.exe"}, pid=123)
        with (tempfile.TemporaryDirectory() as folder,
              patch.dict(os.environ, {"LOCALAPPDATA": folder}),
              patch("psutil.process_iter", return_value=[active]),
              self.assertRaisesRegex(RuntimeError, "already active")):
            with local_recurdyn_slot():
                self.fail("existing solver was ignored")


if __name__ == "__main__":
    unittest.main()
