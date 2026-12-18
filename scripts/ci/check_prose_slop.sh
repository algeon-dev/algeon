#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "${ROOT}"

exec python3 - "$@" <<'PY'
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

DEFAULT_TARGETS = ["website/docs", "AGENTS.md", "scripts/AGENTS.md", ".agents/skills",
                   ".config/policies/algeon_domain_anti_slop.md", *Path("components").glob("*/AGENTS.md")]
DOC_EXTENSIONS = {".md", ".mdx", ".markdown", ".txt"}

BANNED_PATTERNS = [
    ("em-dash ('—')", re.compile(r"\u2014")),
    ("banned phrase 'delve'", re.compile(r"\bdelv(?:e[sd]?|ing)\b", re.IGNORECASE)),
    ("banned phrase 'seamlessly'", re.compile(r"\bseamlessly\b", re.IGNORECASE)),
    ("banned phrase 'pivotal'", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("banned phrase 'testament to'", re.compile(r"\btestament to\b", re.IGNORECASE)),
    ("banned phrase 'robust and scalable'", re.compile(r"\brobust and scalable\b", re.IGNORECASE)),
    ("banned phrase 'in today\'s data landscape'", re.compile(r"\bin today['\u2019]s data landscape\b", re.IGNORECASE)),
    ("banned phrase 'revolutionize'", re.compile(r"\brevolutioniz(?:e[sd]?|ing)\b", re.IGNORECASE)),
    ("banned phrase 'harness the power of'", re.compile(r"\bharness the power of\b", re.IGNORECASE)),
]

def collect_files(mode, targets, excludes):
    files = []
    if mode in ("staged", "changed"):
        base = "--cached" if mode == "staged" else "HEAD"
        output = subprocess.check_output(["git", "diff", "--name-only", "-z", "--diff-filter=d", base, "--", *targets])
        for name in output.split(b"\0"):
            path = Path(os.fsdecode(name))
            if path.suffix.lower() in DOC_EXTENSIONS:
                files.append(path)
    else:
        for target in targets or DEFAULT_TARGETS:
            path = Path(target)
            if path.is_file():
                files.append(path)
            elif path.is_dir():
                files.extend(item for item in path.rglob("*") if item.suffix.lower() in DOC_EXTENSIONS and item.is_file())
            else:
                sys.exit(f"error: target path does not exist: {target}")

    return [path for path in sorted(set(files)) if not any(pattern.search(path.as_posix()) for pattern in excludes)]

def scan_file(path, staged):
    violations = []
    try:
        data = subprocess.check_output(["git", "show", f":{path}"]) if staged else path.read_bytes()
        lines = data.decode("utf-8", errors="replace").splitlines(keepends=True)
    except (OSError, subprocess.CalledProcessError) as err:
        return [f"{path}: cannot read file: {err}"]

    # Validate YAML front matter on markdown documents starting with '---'
    if path.suffix.lower() in {".md", ".mdx", ".markdown"} and lines and lines[0].strip() == "---":
        closing_idx = None
        for idx in range(1, len(lines)):
            if lines[idx].strip() in ("---", "..."):
                closing_idx = idx
                break
        if closing_idx is None:
            violations.append(f"{path}:1: unclosed front matter delimiter '---'")
        elif yaml is None:
            violations.append(
                f"{path}:1: PyYAML (python3-yaml) is required to validate front matter"
            )
        else:
            fm_text = "".join(lines[1:closing_idx])
            try:
                parsed = yaml.safe_load(fm_text)
                if parsed is not None and not isinstance(parsed, dict):
                    violations.append(
                        f"{path}:1: invalid front matter: expected YAML mapping (key-value pairs)"
                    )
            except yaml.YAMLError as err:
                mark = getattr(err, "problem_mark", None)
                line_no = (mark.line + 2) if mark else 1
                col_no = (mark.column + 1) if mark else 1
                problem = getattr(err, "problem", str(err))
                violations.append(
                    f"{path}:{line_no}:{col_no}: invalid front matter YAML: {problem}"
                )
            except Exception as err:
                violations.append(
                    f"{path}:1: invalid front matter YAML: {err}"
                )

    fence_tag = ""

    for line_idx, raw_line in enumerate(lines, 1):
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()

        if fence_tag:
            if stripped.startswith(fence_tag) and not stripped.strip(fence_tag[0]):
                fence_tag = ""
            continue
        fence = re.match(r"`{3,}|~{3,}", stripped)
        if fence:
            fence_tag = fence.group()
            continue

        # Strip inline code spans (e.g. `—`, `delve`) to avoid flagging definitions
        prose_line = re.sub(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", " ", line)

        for label, pattern in BANNED_PATTERNS:
            match = pattern.search(prose_line)
            if match:
                snippet = line.strip()
                if len(snippet) > 80:
                    snippet = snippet[:77] + "..."
                violations.append(
                    f"{path}:{line_idx}: {label}: \"{snippet}\""
                )

    return violations

def main():
    parser = argparse.ArgumentParser(prog="check_prose_slop.sh", allow_abbrev=False,
        description="Check wording and YAML front matter. Defaults to website/docs and agent guidance.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--staged", dest="mode", action="store_const", const="staged", help="Read changed documents from the index")
    modes.add_argument("--changed", dest="mode", action="store_const", const="changed", help="Read tracked changes against HEAD")
    parser.add_argument("--exclude", action="append", default=[], help="Exclude paths matching this regex (repeatable)")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    try:
        files = collect_files(args.mode, args.paths, [re.compile(pattern) for pattern in args.exclude])
    except (re.error, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    total_violations = [issue for path in files for issue in scan_file(path, args.mode == "staged")]

    if total_violations:
        print("\n".join(total_violations), file=sys.stderr)
        print(
            f"\nFAIL: check_prose_slop found {len(total_violations)} violation(s) "
            f"across {len(files)} file(s).",
            file=sys.stderr
        )
        sys.exit(1)

    print(f"prose anti-slop checks passed: {len(files)} file(s) checked.")
    sys.exit(0)

if __name__ == "__main__":
    main()
PY
