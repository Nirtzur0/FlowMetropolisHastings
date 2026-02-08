from __future__ import annotations

import argparse
import subprocess
import sys


def _git_diff_names(base: str, head: str) -> list[str]:
    out = subprocess.check_output(["git", "diff", "--name-only", base, head], text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def _is_zero_sha(sha: str) -> bool:
    s = sha.strip().lower()
    return bool(s) and set(s) == {"0"}


def main() -> int:
    p = argparse.ArgumentParser(description="Enforce docs guardrails based on changed paths.")
    p.add_argument("--base", default="", help="Base git ref/SHA (e.g. PR base sha).")
    p.add_argument("--head", default="HEAD", help="Head git ref/SHA (default: HEAD).")
    p.add_argument(
        "--worktree",
        action="store_true",
        help="Diff base against the current working tree instead of a head SHA (local smoke).",
    )
    args = p.parse_args()

    base = args.base.strip()
    head = args.head.strip()
    if not base or _is_zero_sha(base):
        # Best-effort fallback for local runs or shallow event payloads.
        base = "HEAD~1"

    try:
        if args.worktree:
            out = subprocess.check_output(["git", "diff", "--name-only", base], text=True)
            changed = [line.strip() for line in out.splitlines() if line.strip()]
        else:
            changed = _git_diff_names(base, head)
    except subprocess.CalledProcessError as e:
        rng = f"{base}..{head}"
        if args.worktree:
            rng = f"{base}..WORKTREE"
        print(f"[guardrails] failed to diff {rng}: {e}", file=sys.stderr)
        return 2

    changed_set = set(changed)

    changed_tests = [p for p in changed if p.startswith("tests/")]
    changed_prod = [p for p in changed if p.startswith("flowmh/")]

    status_doc = "docs/implementation/00_status.md"
    test_checklist = "docs/implementation/checklists/03_test_refactor.md"
    any_impl_checklist_or_epic = any(
        p.startswith("docs/implementation/checklists/")
        or p.startswith("docs/implementation/epics/")
        for p in changed
    )

    failures: list[str] = []

    # Guardrail: production code changes must update execution tracking docs.
    if changed_prod:
        if status_doc not in changed_set:
            failures.append(
                f"Production code changed ({len(changed_prod)} files) but {status_doc} not updated."
            )
        if not any_impl_checklist_or_epic:
            failures.append(
                "Production code changed but no implementation checklist/epic doc updated under "
                "docs/implementation/checklists/ or docs/implementation/epics/."
            )

    # Guardrail: test structure changes must update test refactor tracking docs.
    if changed_tests:
        missing_docs = [d for d in (status_doc, test_checklist) if d not in changed_set]
        if missing_docs:
            failures.append(
                "Tests changed but required tracking docs not updated: "
                + ", ".join(missing_docs)
                + f". (tests changed: {len(changed_tests)} files)"
            )

    if failures:
        print("[guardrails] FAILED", file=sys.stderr)
        for msg in failures:
            print(f"- {msg}", file=sys.stderr)
        return 1

    print("[guardrails] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
