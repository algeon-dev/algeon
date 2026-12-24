#!/usr/bin/env python3
"""Exercise gate ordering and environment propagation without Cargo builds."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("toolchain_environment", ROOT / "scripts/ci/cargo_toolchain_environment.py")
ENVIRONMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENVIRONMENT)


def package(name: str, links: str | None = None, deps: tuple[tuple[str, str | None], ...] = ()) -> tuple[dict, dict]:
    return ({"id": name, "name": name, "links": links},
            {"id": name, "deps": [{"pkg": dep, "dep_kinds": [{"kind": kind}]} for dep, kind in deps]})


# `consumer` builds against `lib` normally, so `lib`'s dev-dependency on the
# native member never reaches it; `vendored` links a library outside the workspace.
NATIVE_FREE_GRAPH = [
    package("sys", links="native"),
    package("vendored", links="zstd"),
    package("plain", deps=(("vendored", None),)),
    package("direct", deps=(("sys", None),)),
    package("builder", deps=(("sys", "build"),)),
    package("lib", deps=(("sys", "dev"),)),
    package("consumer", deps=(("lib", None),)),
]
NATIVE_FREE_METADATA = {
    "packages": [node[0] for node in NATIVE_FREE_GRAPH],
    "workspace_members": [node[0]["id"] for node in NATIVE_FREE_GRAPH if node[0]["id"] != "vendored"],
    "resolve": {"nodes": [node[1] for node in NATIVE_FREE_GRAPH]},
}
RUN_ID = "b1ad86f2-069a-4a66-9640-c8611120a110"
CPU_FILTER = "not group(gpu) & not group(gpu-exclusive)"


class GateTests(unittest.TestCase):
    def run_gate(self, build_status: int = 0, test_status: int = 0, metadata_status: int = 0,
                 mode: str | None = None, cargo_env: bool = True, missing_shard: bool = False,
                 doctest_status: int = 0, recorded: bool = False,
                 custom_logs: bool = False) -> tuple[list[dict], str, dict[str, str]]:
        with tempfile.TemporaryDirectory(prefix="algeon-check-all-") as temporary:
            root = Path(temporary)
            script = (ROOT / "scripts/check_all.sh").read_text()
            (root / "scripts/ci/tests").mkdir(parents=True)
            (root / "scripts/check_all.sh").write_text(script)
            shutil.copy(ROOT / "scripts/ci/cargo_toolchain_environment.py", root / "scripts/ci")
            shutil.copy(ROOT / "scripts/ci/native_free_packages.py", root / "scripts/ci")
            (root / "scripts/dev").mkdir()
            shutil.copy(ROOT / "scripts/dev/fmt.sh", root / "scripts/dev")
            (root / ".config/policies/public-api").mkdir(parents=True)
            shutil.copy(ROOT / ".config/policies/nightly-toolchain.txt", root / ".config/policies")
            shutil.copy(ROOT / ".config/policies/public-api/TOOLCHAIN.txt", root / ".config/policies/public-api")
            for name in re.findall(r"scripts/[\w/.-]+\.(?:sh|py)", script):
                path = root / name
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("exit 0\n" if name.endswith(".sh") else "pass\n")
            wrapper = root / "scripts/ci/nextest_gpu_lock.sh"
            wrapper.write_text('#!/usr/bin/env bash\nshift\nexec "$@"\n')
            wrapper.chmod(0o755)
            (root / "scripts/ci/check_public_api_surface.sh").write_text('exec cargo public-api "$@"\n')
            bindir = root / "bin"
            bindir.mkdir()
            git = bindir / "git"
            git.write_text('#!/usr/bin/env bash\n[[ "$*" == *"rev-parse HEAD"* ]] && echo test-head\nexit 0\n')
            git.chmod(0o755)
            packages = re.search(r"FEATURE_ISOLATION_SHARDS=\((.*?)\n\)", script, re.DOTALL)[1]
            packages = " ".join(re.findall(r'"([^"]+)"', packages)).split()
            if missing_shard:
                packages.append("new-workspace-member")
            shared_junit = root / "target/nextest/gate/junit.xml"
            shared_junit.parent.mkdir(parents=True)
            shared_junit.write_text("stale report")
            mock = bindir / "cargo"
            mock.write_text('''#!/usr/bin/env python3
import json, os, sys, tomllib
from pathlib import Path
args = sys.argv[1:]
def event(kind):
    with open(os.environ["GATE_EVENTS"], "a") as log:
        log.write(json.dumps({"kind": kind, "args": args, "loader": os.environ.get("LD_LIBRARY_PATH"), "nice": os.getpriority(os.PRIO_PROCESS, 0),
                              "docs_rs": os.environ.get("DOCS_RS"), "target_dir": os.environ.get("CARGO_TARGET_DIR")}) + "\\n")
event("command")
if args == ["nextest", "show-config", "version"]:
    print("cargo-nextest test-version")
elif args == ["hack", "--version"]:
    print("cargo-hack 0.6.45")
elif args == ["public-api", "--version"]:
    toolchain = Path(".config/policies/public-api/TOOLCHAIN.txt").read_text()
    print(toolchain.splitlines()[0].removeprefix("cargo-public-api: "))
elif "config" in args and os.environ["GATE_CARGO_ENV"] == "0":
    # Like Cargo on a host whose configuration has no [env] table.
    if "env" in args:
        print("error: config value `env` is not set", file=sys.stderr)
        sys.exit(101)
    print('alias.nt = ["nextest"] # /repo/.cargo/config.toml')
elif "config" in args:
    print('env.CUDA_HOME.value = "/forced/cuda" # /machine/.cargo/config.toml')
    print('env.CUDA_HOME.force = true # /machine/.cargo/config.toml')
elif "--print-command-list" in args:
    packages = json.loads(os.environ["GATE_PACKAGES"]) if "--workspace" in args else [args[i + 1] for i, arg in enumerate(args) if arg == "-p"]
    print("\\n".join(packages))
elif args[:1] == ["metadata"] and "GATE_NATIVE_FREE_METADATA" in os.environ:
    print(os.environ["GATE_NATIVE_FREE_METADATA"])
elif args[:1] == ["metadata"]:
    print(json.dumps({"mock_cargo_metadata": True}))
    sys.exit(int(os.environ["GATE_METADATA_STATUS"]))
elif args[:2] == ["nextest", "list"]:
    metadata = Path(args[args.index("--cargo-metadata") + 1])
    assert json.loads(metadata.read_text()) == {"mock_cargo_metadata": True}
    with open(os.environ["GATE_STARTED"], "w") as started:
        started.write("started\\n")
    with open(os.environ["GATE_RELEASE"]) as release:
        release.read(1)
    event("build-finished")
    print(json.dumps({"mock_binaries_metadata": True}))
    sys.exit(int(os.environ["GATE_BUILD_STATUS"]))
elif args[:3] == ["nextest", "store", "info"]:
    assert args[3:] == ["--no-pager", os.environ["GATE_RUN_ID"]]
    sys.exit(os.environ["GATE_RECORDED"] != "1")
elif args[:2] == ["nextest", "run"] and "-p" in args:
    sys.exit(int(os.environ["GATE_TEST_STATUS"]))
elif args[:2] == ["nextest", "run"] or args[:1] == ["nt"]:
    profile = "default"
    if args[0] == "nt":
        assert os.environ["GATE_MODE"] == "--fast"
        assert args[args.index("-E") + 1] == os.environ["GATE_CPU_FILTER"]
    else:
        profile = args[args.index("-P") + 1]
        assert profile == "gate"
        config = Path(args[args.index("--tool-config-file") + 1].split(":", 1)[1])
        with config.open("rb") as source:
            log_dir = Path(tomllib.load(source)["store"]["dir"])
        for flag, key in [("--cargo-metadata", "mock_cargo_metadata"), ("--binaries-metadata", "mock_binaries_metadata")]:
            metadata = Path(args[args.index(flag) + 1])
            assert metadata.parent == log_dir
            assert json.loads(metadata.read_text()) == {key: True}
        assert "--workspace" not in args and "--all-features" not in args
        event("metadata-loaded")
        junit = log_dir / profile / "junit.xml"
        junit.parent.mkdir()
        junit.write_text(os.environ["GATE_RUN_ID"])
    assert args[args.index("--color") + 1] == "never"
    print(f' Nextest run ID {os.environ["GATE_RUN_ID"]} with nextest profile: {profile}')
    print("     Summary [   0.019s] mock test run")
    if os.environ["GATE_RECORDED"] == "1":
        print("(hint: cargo nextest run -R latest to rerun failing tests)")
    sys.exit(int(os.environ["GATE_TEST_STATUS"]))
elif args[:1] == ["test"]:
    assert "--doc" in args
    sys.exit(int(os.environ["GATE_DOCTEST_STATUS"]))
''')
            mock.chmod(0o755)
            events_path = root / "events.jsonl"
            started, release = root / "started", root / "release"
            os.mkfifo(started)
            os.mkfifo(release)
            started_fd = os.open(started, os.O_RDWR | os.O_NONBLOCK)
            release_fd = os.open(release, os.O_RDWR | os.O_NONBLOCK)
            environ = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", CUDA_HOME="/shell/cuda", LD_LIBRARY_PATH="polluted:polluted", GATE_EVENTS=str(events_path), GATE_STARTED=str(started), GATE_RELEASE=str(release), GATE_PACKAGES=json.dumps(packages), GATE_BUILD_STATUS=str(build_status), GATE_TEST_STATUS=str(test_status), GATE_METADATA_STATUS=str(metadata_status), GATE_CARGO_ENV=str(int(cargo_env)))
            environ["GATE_DOCTEST_STATUS"] = str(doctest_status)
            # An enclosing gate's settings would redirect these mock runs into
            # its own log directory and Cargo target.
            for name in ("CHECK_ALL_PHASE_LOG_DIR", "DOCS_RS", "CARGO_TARGET_DIR", "ALGEON_TEST_CASES"):
                environ.pop(name, None)
            environ.update(GATE_MODE=mode or "", GATE_RUN_ID=RUN_ID, GATE_CPU_FILTER=CPU_FILTER,
                           GATE_RECORDED=str(int(recorded)))
            if custom_logs:
                environ["CHECK_ALL_PHASE_LOG_DIR"] = str(root / 'logs "quoted" \\path 測試')
            if mode == "--native-free":
                environ["GATE_NATIVE_FREE_METADATA"] = json.dumps(NATIVE_FREE_METADATA)
            try:
                process = subprocess.Popen(["bash", "scripts/check_all.sh", *([mode] if mode else [])], cwd=root, env=environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
                try:
                    if not metadata_status and not mode:
                        self.assertTrue(select.select([started_fd], [], [], 10)[0], "gate did not reach the compile barrier")
                        os.read(started_fd, 1024)
                        before = [json.loads(line) for line in events_path.read_text().splitlines()]
                        self.assertFalse(any(event["args"][0] in ("clippy", "check", "doc") or event["args"][:2] == ["hack", "check"] for event in before))
                        os.write(release_fd, b"x")
                    output, _ = process.communicate(timeout=20)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
            finally:
                os.close(started_fd)
                os.close(release_fd)
            failed = build_status or test_status or metadata_status or missing_shard or doctest_status
            self.assertEqual(process.returncode, 1 if failed else 0, output)
            events = [json.loads(line) for line in events_path.read_text().splitlines()]
            rows = {}
            log_dir = (root / "target/check-all/latest").resolve()
            for row in (log_dir / "summary.tsv").read_text().splitlines()[1:]:
                name, status, *_ = row.split("\t")
                rows[name] = status
            junit = log_dir / "gate/junit.xml"
            if "tests" in rows and not rows["tests"].startswith("SKIP"):
                self.assertEqual(junit.read_text(), RUN_ID)
            else:
                self.assertFalse(junit.exists())
            self.assertEqual(shared_junit.read_text(), "stale report")
            canonical = ":".join(str(root / "target/native" / name) for name in ("cudf-install/lib", "cuvs-install/lib", "cugraph-install/lib", "cuml-install/lib", "cugraph-build"))
            self.assertEqual({event["loader"] for event in events}, {canonical})
            self.assertIn(f"check_all: Cargo CUDA_HOME={'/forced/cuda' if cargo_env else '/shell/cuda'}", output)
            if not mode:
                self.assertTrue(any(event["args"][:1] == ["test"] for event in events), "doctests did not run")
            for event in events:
                if event["args"][0] in ("clippy", "check", "doc") or event["args"][:2] == ["hack", "check"] and "--print-command-list" not in event["args"]:
                    self.assertEqual(event["nice"], min(os.getpriority(os.PRIO_PROCESS, 0) + 10, 19), event)
            return events, output, rows

    def test_compile_barrier_loader_and_low_priority_checks(self):
        events, _, rows = self.run_gate()
        self.assertEqual(rows["test-build"], "PASS")
        self.assertEqual(rows["tests"], "PASS")
        build_index = next(index for index, event in enumerate(events) if event["kind"] == "build-finished")
        self.assertTrue(all(index > build_index for index, event in enumerate(events) if event["args"][0] in ("clippy", "check", "doc")))
        builds = [event for event in events if event["kind"] == "command" and event["args"][:2] == ["nextest", "list"]]
        self.assertEqual(len(builds), 1)
        self.assertIn("--workspace", builds[0]["args"])
        self.assertIn("--all-features", builds[0]["args"])
        self.assertIn("binaries-only", builds[0]["args"])
        self.assertIn("--locked", builds[0]["args"])
        self.assertTrue(any(event["kind"] == "metadata-loaded" for event in events))
        for command in ("metadata", "test", "doc"):
            calls = [event["args"] for event in events if event["args"][0] == command]
            self.assertTrue(calls)
            self.assertTrue(all("--locked" in args for args in calls), calls)
        nightly = "+" + (ROOT / ".config/policies/nightly-toolchain.txt").read_text().strip()
        self.assertIn([nightly, "fmt", "--all", "--check"], [event["args"] for event in events])
        self.assertTrue(any(event["args"][:2] == [nightly, "-Z"] for event in events))
        for event in events:
            command = event["args"][0]
            if "--version" in event["args"] or "show-config" in event["args"]:
                continue
            if command in ("nextest", "test") or "--bin" in event["args"]:
                self.assertIsNone(event["docs_rs"], event)
            elif command in ("clippy", "doc", "hack", "public-api"):
                self.assertEqual(event["docs_rs"], "1", event)
                self.assertTrue(event["target_dir"], event)
        checks = [event["args"] for event in events
                  if event["args"][0] in ("check", "clippy") and "--workspace" in event["args"]]
        self.assertEqual(len(checks), 1)
        self.assertTrue({"clippy", "--all-targets", "--all-features", "--locked"}.issubset(checks[0]))

    def test_missing_feature_shard_fails_before_building_the_matrix(self):
        events, _, rows = self.run_gate(missing_shard=True)
        self.assertEqual(rows["feature-isolation"], "FAIL(1)")
        self.assertFalse(any("--each-feature" in event["args"] and "--print-command-list" not in event["args"]
                             for event in events))

    def test_compile_failure_skips_execution_and_continues_checks(self):
        events, output, rows = self.run_gate(build_status=7)
        self.assertEqual(rows["test-build"], "FAIL(7)")
        self.assertEqual(rows["tests"], "SKIP(test-build-failed)")
        self.assertFalse(any(event["args"][:2] == ["nextest", "run"] for event in events))
        self.assertEqual(rows["feature-isolation"], "PASS")
        self.assertNotIn("nextest summary", output)

    def test_metadata_failure_skips_build_and_execution(self):
        events, _, rows = self.run_gate(metadata_status=6)
        self.assertEqual(rows["test-build"], "FAIL(6)")
        self.assertEqual(rows["tests"], "SKIP(test-build-failed)")
        self.assertFalse(any(event["args"][:2] in (["nextest", "list"], ["nextest", "run"]) for event in events))
        self.assertEqual(rows["feature-isolation"], "PASS")

    def test_execution_failure_still_runs_doctests(self):
        _, output, rows = self.run_gate(test_status=9, recorded=True, custom_logs=True)
        self.assertEqual(rows["tests"], "FAIL(9)")
        self.assertEqual(rows["doctests"], "PASS")
        self.assertEqual(re.findall(r"^--- ([\w-]+): nextest summary ---$", output, re.MULTILINE), ["tests"])
        self.assertIn(f"Rerun from this recording: cargo nt -P gate -R {RUN_ID}", output)
        self.assertNotIn("-R latest", output)

    def test_cpu_retry_preserves_scope_with_or_without_recording(self):
        command = f"cargo nt -E '{CPU_FILTER}'"
        for recorded in (True, False):
            with self.subTest(recorded=recorded):
                _, output, rows = self.run_gate(test_status=9, mode="--fast", recorded=recorded)
                self.assertEqual(rows["cpu-tests"], "FAIL(9)")
                self.assertEqual(re.findall(r"^--- ([\w-]+): nextest summary ---$", output, re.MULTILINE), ["cpu-tests"])
                if recorded:
                    self.assertIn(f"Rerun from this recording: {command} -R {RUN_ID}", output)
                else:
                    self.assertIn(f"Repeat this test selection: {command}\n", output)
                    self.assertNotIn(" -R ", output)
                self.assertNotIn("-R latest", output)

    def test_doctest_failure_has_no_nextest_summary(self):
        _, output, rows = self.run_gate(doctest_status=9)
        self.assertEqual(rows["tests"], "PASS")
        self.assertEqual(rows["doctests"], "FAIL(9)")
        self.assertIn("FAILED PHASES\ndoctests: ", output)
        self.assertNotIn("nextest summary", output)

    def test_native_free_mode_runs_docs_rs_checks_and_native_free_tests(self):
        events, output, rows = self.run_gate(mode="--native-free", cargo_env=False)
        self.assertEqual(set(rows), {"gate", "rustfmt", "native-sources", "policy-scripts", "clippy", "orphan-sources", "rustdoc",
                                     "native-free-tests", "shipped-clippy", "msrv", "docsrs-native-free",
                                     "public-api-consumers", "publication-policy"})
        self.assertEqual(set(rows.values()), {"PASS"}, output)
        self.assertIn("PARTIAL", output)
        cargo = [event for event in events if event["args"][0] in ("clippy", "doc", "metadata", "nextest", "hack")
                 and "--version" not in event["args"] and "show-config" not in event["args"]]
        self.assertTrue(cargo)
        for event in cargo:
            self.assertEqual(event["docs_rs"], "1", event)
            self.assertTrue(event["target_dir"].endswith("/target/native-free"), event)
        self.assertFalse(any(event["args"][:1] == ["test"] or event["args"][:2] == ["nextest", "list"] for event in events))
        runs = [event["args"] for event in events if event["args"][:2] == ["nextest", "run"]]
        self.assertEqual(len(runs), 1)
        selected = [runs[0][index + 1] for index, arg in enumerate(runs[0]) if arg == "-p"]
        self.assertEqual(selected, ["consumer", "plain"])

    def test_native_free_test_failure_fails_the_mode(self):
        _, output, rows = self.run_gate(test_status=9, mode="--native-free")
        self.assertEqual(rows["native-free-tests"], "FAIL(9)")
        self.assertEqual(rows["msrv"], "PASS")
        self.assertIn("FAIL: native-free checks reported problems.", output)
        self.assertEqual(re.findall(r"^--- ([\w-]+): nextest summary ---$", output, re.MULTILINE), ["native-free-tests"])

    def test_full_and_fast_reject_inherited_case_filter_before_cargo(self):
        with tempfile.TemporaryDirectory(prefix="algeon-check-all-selection-") as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            (root / ".config/policies").mkdir(parents=True)
            shutil.copy(ROOT / "scripts/check_all.sh", root / "scripts")
            shutil.copy(ROOT / ".config/policies/nightly-toolchain.txt", root / ".config/policies")
            cargo = root / "cargo"
            cargo.write_text('#!/usr/bin/env bash\necho "unexpected Cargo invocation"\nexit 77\n')
            cargo.chmod(0o755)
            environ = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", ALGEON_TEST_CASES="left_build")
            for args in ([], ["--fast"]):
                with self.subTest(args=args):
                    result = subprocess.run(["bash", "scripts/check_all.sh", *args], cwd=root, env=environ,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2, result.stdout)
                    self.assertIn("ALGEON_TEST_CASES must be unset or empty", result.stdout)
                    self.assertNotIn("unexpected Cargo invocation", result.stdout)
                    self.assertFalse((root / "target/check-all").exists())

    def test_toolchain_diagnostics_apply_cargo_precedence_and_relative_paths(self):
        values = ENVIRONMENT.effective_environment('''
env.CC = "/config/cc"
env.CXX.value = "/config/cxx"
env.CXX.force = true
env.CUDACXX.value = "cuda/bin/nvcc" # /workspace/.cargo/config.toml
env.CUDACXX.relative = true # /workspace/.cargo/config.toml
''', {"CC": "/shell/cc", "CXX": "/shell/cxx", "CUDA_HOME": "/shell/cuda"})
        self.assertEqual(values["CC"], "/shell/cc")
        self.assertEqual(values["CXX"], "/config/cxx")
        self.assertEqual(values["CUDACXX"], "/workspace/cuda/bin/nvcc")
        self.assertEqual(values["CUDA_HOME"], "/shell/cuda")
        self.assertIsNone(values["CUDA_PATH"])


if __name__ == "__main__":
    unittest.main()
