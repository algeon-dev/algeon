#!/usr/bin/env python3
"""Inspect the local validation environment without building or installing tools."""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[2]
# Import the gate's Cargo resolver without creating a __pycache__ directory.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts/ci"))
from cargo_toolchain_environment import TOOLCHAIN_KEYS, effective_environment


NATIVE_PREFIXES = ("cudf-install", "cuvs-install", "cugraph-install", "cuml-install", "cugraph-build")


def probe(root: Path, environ: dict[str, str], *args: str) -> str | None:
    try:
        result = subprocess.run(
            args, cwd=root, env={**environ, "RUSTUP_AUTO_INSTALL": "0"},
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def show_value(key: str, value: str | list[str] | None) -> None:
    print(f"  {key} = {value!r}" if value is not None else f"  {key} is unset")


def nextest_recording(root: Path, environ: dict[str, str]) -> str:
    override = environ.get("NEXTEST_USER_CONFIG_FILE")
    home_config = Path(environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = root / override if override else home_config / "nextest/config.toml"
    user_config = {}
    if override != "none":
        try:
            user_config = tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if override:
                return "unknown (configured user file is missing)"
        except (OSError, ValueError):
            return "unknown (could not read nextest user config)"
    experimental = user_config.get("experimental", {})
    record = user_config.get("record", {})
    if not isinstance(experimental, dict) or not isinstance(record, dict):
        return "unknown (invalid nextest user config)"
    enabled = experimental.get("record") is True or environ.get("NEXTEST_EXPERIMENTAL_RECORD") == "1"
    if enabled and record.get("enabled") is True:
        return "enabled in local settings"
    return "disabled in local settings (see nextest setup in Build Prerequisites)"


def show_rustflags(config: dict, environ: dict[str, str]) -> None:
    for key in ("CARGO_ENCODED_RUSTFLAGS", "RUSTFLAGS"):
        if key in environ:
            print(f"  {key} takes precedence over the workspace target rustflags")
            break
    overrides = sorted(
        key for key in environ
        if key == "CARGO_BUILD_RUSTFLAGS" or re.fullmatch(r"CARGO_TARGET_.+_(RUSTFLAGS|LINKER)", key)
    )
    if overrides:
        print(f"  Cargo flag or linker environment settings: {', '.join(overrides)}")
    build = config.get("build", {})
    show_value("Cargo build.target", environ.get("CARGO_BUILD_TARGET", build.get("target")))
    show_value("CARGO_TARGET_DIR", environ.get("CARGO_TARGET_DIR"))
    target_dir = environ.get("CARGO_BUILD_TARGET_DIR", build.get("target-dir"))
    if target_dir is not None:
        show_value("Cargo build.target-dir", target_dir)
    if "rustflags" in build:
        print("  Cargo build.rustflags is configured as a fallback")


def show_native(root: Path, config: dict, environ: dict[str, str]) -> None:
    print("Default native prefix directories")
    native_root = root / "target/native"
    for directory in NATIVE_PREFIXES:
        status = "present" if (native_root / directory).is_dir() else "missing"
        print(f"  target/native/{directory}: {status}")

    configured_env = config.get("env", {})
    selectors = sorted(
        key for key in environ.keys() | configured_env.keys()
        if key in ("ALGEON_NATIVE_DIR", "INSTALL_PREFIX")
        or key.startswith(("CUDF_", "CUVS_", "CUGRAPH_", "CUML_"))
    )
    print(f"  Native selector overrides in shell or Cargo [env]: {', '.join(selectors) or 'none'}")
    show_value("LD_LIBRARY_PATH", environ.get("LD_LIBRARY_PATH"))
    if "LD_LIBRARY_PATH" in configured_env:
        print("  LD_LIBRARY_PATH also has a Cargo [env] setting")


def show_gate(root: Path) -> None:
    summary = "target/check-all/latest/summary.tsv"
    phase_status = r"PASS|FAIL(\(\d+\))?|RUNNING|PENDING|SKIP\([a-z0-9-]+\)"
    try:
        with (root / summary).open(encoding="utf-8") as stream:
            updated = datetime.fromtimestamp(os.fstat(stream.fileno()).st_mtime, UTC)
            statuses = {
                row["phase"]: row["status"] for row in csv.DictReader(stream, delimiter="\t")
                if re.fullmatch(r"[a-z][a-z0-9-]*", row.get("phase") or "")
                and re.fullmatch(phase_status, row.get("status") or "")
            }
    except (OSError, ValueError, csv.Error):
        print(f"Latest gate summary unavailable at {summary}")
        return
    status = statuses.pop("gate", "unknown")
    print(f"Latest gate recorded {status} at {updated.isoformat(timespec='seconds')}")
    if issues := [f"{phase}={status}" for phase, status in statuses.items() if status != "PASS"]:
        print(f"  {', '.join(issues)}")
    print(f"  See {summary}. This snapshot can be stale or from a partial gate.")


def report(root: Path, environ: dict[str, str]) -> None:
    print(f"Algeon development environment in {str(root)!r}")
    print("Rust tools")
    nightly = (root / ".config/policies/nightly-toolchain.txt").read_text(encoding="utf-8").strip()
    # `rustup run` requires an existing toolchain unless explicitly asked to install it.
    pinned = ("rustup", "run", nightly)
    for label, args in (
        ("Active toolchain", ("rustup", "show", "active-toolchain")),
        (f"Cargo on {nightly}", (*pinned, "cargo", "--version")),
        (f"Rustfmt on {nightly}", (*pinned, "rustfmt", "--version")),
        ("Clippy", ("cargo", "clippy", "--version")),
        ("Nextest", ("cargo", "nextest", "--version")),
    ):
        version = probe(root, environ, *args)
        print(f"  {label}: {version.splitlines()[0] if version else 'unavailable'}")
        if label == "Nextest" and version:
            print(f"  Nextest recording: {nextest_recording(root, environ)}")

    cargo_config = probe(
        root, environ, *pinned, "cargo", "--offline", "-Z", "unstable-options",
        "config", "get", "--format", "toml", "--show-origin",
    )
    keys = TOOLCHAIN_KEYS + ("DOCS_RS", "ALGEON_TEST_CASES")
    try:
        config = tomllib.loads(cargo_config or "")
        effective = effective_environment(cargo_config or "", environ, keys)
    except (KeyError, ValueError):
        cargo_config, config = None, {}
        effective = {key: environ.get(key) for key in keys}
    print(f"Cargo toolchain configuration (pinned {nightly})")
    if cargo_config is None:
        print("  Merged config unavailable. Toolchain values below come from the shell.")
    for key in TOOLCHAIN_KEYS:
        show_value(key, effective[key])
    show_rustflags(config, environ)
    show_native(root, config, environ)

    print("Test environment")
    show_value("DOCS_RS", effective["DOCS_RS"])
    show_value("ALGEON_TEST_CASES", effective["ALGEON_TEST_CASES"])
    show_value("CUDA_VISIBLE_DEVICES", environ.get("CUDA_VISIBLE_DEVICES"))
    devices = probe(root, environ, "nvidia-smi", "--query-gpu=index,name,compute_cap", "--format=csv,noheader")
    inventory = " | ".join(devices.splitlines()) if devices else "unavailable"
    print(f"  NVIDIA driver inventory (before CUDA masking): {inventory}")
    show_gate(root)


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report(ROOT, dict(os.environ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
