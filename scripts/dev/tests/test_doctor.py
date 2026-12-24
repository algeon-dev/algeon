from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from doctor import nextest_recording, show_gate, show_native, show_rustflags


class DoctorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = StringIO()

    def test_reports_rustflags_precedence_without_exposing_values(self):
        config = {"build": {"rustflags": ["config-secret"]}}
        shell = {
            "CARGO_ENCODED_RUSTFLAGS": "encoded-secret",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS": "target-secret",
            "RUSTFLAGS": "shell-secret",
        }
        with redirect_stdout(self.output):
            show_rustflags(config, shell)

        output = self.output.getvalue()
        self.assertIn("CARGO_ENCODED_RUSTFLAGS takes precedence", output)
        self.assertIn("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", output)
        self.assertIn("Cargo build.rustflags is configured", output)
        self.assertNotIn("secret", output)

    def test_reports_prefix_directories_and_shell_and_cargo_selectors(self):
        (self.root / "target/native/cuvs-install").mkdir(parents=True)
        config = {"env": {"CUVS_ROOT": "/secret/cuvs"}}
        shell = {"CUDF_INSTALL_DIR": "/secret/cudf", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"}
        with redirect_stdout(self.output):
            show_native(self.root, config, shell)

        output = self.output.getvalue()
        self.assertIn("target/native/cuvs-install: present", output)
        self.assertIn("target/native/cudf-install: missing", output)
        self.assertIn("CUDF_INSTALL_DIR, CUVS_ROOT", output)
        self.assertIn("LD_LIBRARY_PATH = '/usr/local/cuda/lib64'", output)
        self.assertNotIn("secret", output)

    def test_reports_gate_status_and_phase_without_showing_log_paths(self):
        run = self.root / "target/check-all/run.recent"
        run.mkdir(parents=True)
        (run.parent / "latest").symlink_to(run)
        (run / "summary.tsv").write_text(
            "phase\tstatus\tstarted\tduration\tlog\n"
            "gate\tFAIL\t12:00:01\t3s\t/secret/gate.log\n"
            "clippy\tFAIL(1)\t12:00:01\t2s\t/secret/clippy.log\n"
            "policy-scripts\tPASS\t12:00:01\t1s\t/secret/policy.log\n",
            encoding="utf-8",
        )
        with redirect_stdout(self.output):
            show_gate(self.root)

        output = self.output.getvalue()
        self.assertIn("Latest gate recorded FAIL", output)
        self.assertIn("clippy=FAIL(1)", output)
        self.assertIn("snapshot can be stale", output)
        self.assertNotIn("secret", output)

    def test_nextest_recording_uses_the_user_config_and_experimental_setting(self):
        config = self.root / "nextest.toml"
        config.write_text("[record]\nenabled = true\n", encoding="utf-8")
        env = {"NEXTEST_USER_CONFIG_FILE": "nextest.toml"}

        self.assertIn("disabled", nextest_recording(self.root, env))
        env["NEXTEST_EXPERIMENTAL_RECORD"] = "1"
        self.assertIn("enabled", nextest_recording(self.root, env))
        del env["NEXTEST_EXPERIMENTAL_RECORD"]
        config.write_text("[experimental]\nrecord = true\n[record]\nenabled = true\n", encoding="utf-8")
        self.assertIn("enabled", nextest_recording(self.root, env))
        env["NEXTEST_USER_CONFIG_FILE"] = "none"
        self.assertIn("disabled", nextest_recording(self.root, env))


if __name__ == "__main__":
    unittest.main()
