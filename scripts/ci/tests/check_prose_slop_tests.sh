#!/usr/bin/env bash
# Policy test for scripts/ci/check_prose_slop.sh.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
CHECK_SCRIPT="${ROOT}/scripts/ci/check_prose_slop.sh"

if [[ ! -x "${CHECK_SCRIPT}" ]]; then
  echo "FAIL: check_prose_slop script not found or not executable at ${CHECK_SCRIPT}" >&2
  exit 1
fi

scratch=$(mktemp -d)
trap 'rm -rf "${scratch}"' EXIT
failures=0

fail() {
  echo "FAIL: $*" >&2
  failures=$((failures + 1))
}

cat <<'EOF' >"${scratch}/clean.md"
# Query Optimization

The planner lowers logical plans into physical candidates.
Each operator adheres to memory bounds and device ledger accounting.
Errors are typed and mapped at system boundaries.
EOF

if ! "${CHECK_SCRIPT}" "${scratch}/clean.md" >/dev/null 2>&1; then
  fail "clean file unexpectedly failed check_prose_slop"
fi

mkdir -p "${scratch}/checkout/website/docs" "${scratch}/checkout/scripts/ci" \
  "${scratch}/checkout/.agents/skills/sample" "${scratch}/checkout/.config/policies" \
  "${scratch}/checkout/docs" "${scratch}/checkout/note"
touch "${scratch}/checkout/AGENTS.md" "${scratch}/checkout/scripts/AGENTS.md" \
  "${scratch}/checkout/.config/policies/algeon_domain_anti_slop.md"
cp "${scratch}/clean.md" "${scratch}/checkout/website/docs/clean.md"
printf 'A private draft \u2014 never scanned.\n' >"${scratch}/checkout/docs/draft.md"
printf 'A private note \u2014 never scanned.\n' >"${scratch}/checkout/note/draft.md"
cp "${CHECK_SCRIPT}" "${scratch}/checkout/scripts/ci/check_prose_slop.sh"
checkout_script="${scratch}/checkout/scripts/ci/check_prose_slop.sh"
if ! (cd "${scratch}/checkout" && "${checkout_script}" >/dev/null 2>&1); then
  fail "default scan read docs/ or note/"
fi
skill="${scratch}/checkout/.agents/skills/sample/SKILL.md"
printf 'A published page \u2014 scanned.\n' >"${skill}"
if "${checkout_script}" >/dev/null 2>&1; then
  fail "default scan missed a violation in an agent skill"
fi
mv "${skill}" "${scratch}/checkout/website/docs/page.md"
if (cd "${scratch}/checkout" && "${checkout_script}" >/dev/null 2>&1); then
  fail "default scan missed a violation under website/docs/"
fi
if (cd "${scratch}/checkout" && "${checkout_script}" missing.md >/dev/null 2>&1); then
  fail "an explicitly named missing path unexpectedly passed"
fi

(
  cd "${scratch}/checkout"
  git init -q
  page='website/docs/說明 page.md'
  mv website/docs/page.md "${page}"
  git add "${page}"
  cp website/docs/clean.md "${page}"
  if output=$("${checkout_script}" --staged 2>&1) || [[ ${output} != *"${page}:1: em-dash"* ]]; then
    echo 'FAIL: a clean working copy hid a staged violation' >&2
    exit 1
  fi
  git add "${page}"
  printf 'delve\n' >"${page}"
  "${checkout_script}" --staged >/dev/null
)

banned_phrases=(
  "delve"
  "delving"
  "seamlessly"
  "pivotal"
  "testament to"
  "robust and scalable"
  "in today's data landscape"
  "revolutionize"
  "revolutionizing"
  "harness the power of"
)

printf '%s\n' "${banned_phrases[@]}" >"${scratch}/phrases.md"
if output=$("${CHECK_SCRIPT}" "${scratch}/phrases.md" 2>&1); then
  fail "banned phrases unexpectedly passed"
fi
for index in "${!banned_phrases[@]}"; do
  [[ ${output} == *"phrases.md:$((index + 1)): banned phrase "*"\"${banned_phrases[index]}\""* ]] ||
    fail "missing diagnostic for '${banned_phrases[index]}'"
done

cat <<'EOF' >"${scratch}/code_ignored.md"
# Documentation of Ban

The following items are banned:
- The em-dash character `—` is prohibited.
- Do not use `delve` or `seamlessly` in prose.

```rust
// In code comments or code strings, delve or — might appear:
let x = "delve";
// test — comment
```

````markdown
```rust
delve
```
````
An inline example with a literal backtick: `` `delve` — ``.
EOF

if ! err_msg=$("${CHECK_SCRIPT}" "${scratch}/code_ignored.md" 2>&1); then
  fail "inline code or code block falsely triggered violation: ${err_msg}"
fi

cat <<'EOF' >"${scratch}/excluded_slop.md"
This file delves into revolutionary systems.
EOF

if ! "${CHECK_SCRIPT}" --exclude "excluded" "${scratch}/excluded_slop.md" >/dev/null 2>&1; then
  fail "--exclude option failed to skip matching file"
fi

cat <<'EOF' >"${scratch}/valid_frontmatter.md"
---
sidebar_position: 1
description: "A valid description: with a quoted colon"
---
# Content
Document content without slop.
EOF

if ! "${CHECK_SCRIPT}" "${scratch}/valid_frontmatter.md" >/dev/null 2>&1; then
  fail "valid front matter unexpectedly failed check"
fi

cat <<'EOF' >"${scratch}/invalid_frontmatter.md"
---
sidebar_position: 1
description: An invalid description: with unquoted colon
---
# Content
Document content.
EOF

cat <<'EOF' >"${scratch}/unclosed_frontmatter.md"
---
sidebar_position: 1
# Content
Document content.
EOF

if output=$("${CHECK_SCRIPT}" "${scratch}"/{invalid,unclosed}_frontmatter.md 2>&1); then
  fail "malformed front matter unexpectedly passed"
fi
[[ ${output} == *"invalid front matter YAML"* ]] || fail "invalid YAML diagnostic missing: ${output}"
[[ ${output} == *"unclosed front matter delimiter"* ]] || fail "unclosed delimiter diagnostic missing: ${output}"

if [[ "${failures}" -ne 0 ]]; then
  echo "check_prose_slop_tests: ${failures} check(s) failed" >&2
  exit 1
fi

echo "check_prose_slop_tests: all checks passed"
