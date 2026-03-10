from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

_DEFERRED_POLICY_DOCS = (
    "docs/reference/release_workflow.md",
    "docs/implementation/checklists/06_release_readiness.md",
    "docs/manifest/11_ci.md",
)

_DEFERRED_POLICY_FIELDS = ("owner", "trigger", "review_date")

_DEFERRED_POLICY_PATTERNS = {
    "owner": re.compile(r"^\s*-\s*Owner:\s*(.+?)\s*$", re.IGNORECASE),
    "trigger": re.compile(r"^\s*-\s*Trigger:\s*(.+?)\s*$", re.IGNORECASE),
    "review_date": re.compile(r"^\s*-\s*(?:Next\s+)?Review date:\s*(.+?)\s*$", re.IGNORECASE),
}

_PROMPT_EXECUTION_PLAN_DOC = "docs/implementation/reports/prompt_execution_plan.md"
_PROMPT_PACKET_PATTERN = re.compile(
    r"^\s*-\s*Packet\s+(\d+)\s+\((completed|recommended now)\):\s+`([^`]+)`",
    re.IGNORECASE,
)
_DEFAULT_PROMPT_WINDOW = 3


def _git_diff_names(base: str, head: str) -> list[str]:
    out = subprocess.check_output(["git", "diff", "--name-only", base, head], text=True)
    return [line.strip() for line in out.splitlines() if line.strip()]


def _is_zero_sha(sha: str) -> bool:
    s = sha.strip().lower()
    return bool(s) and set(s) == {"0"}


def _normalize_metadata_value(value: str) -> str:
    compact = " ".join(value.strip().split())
    if compact.endswith("."):
        compact = compact[:-1]
    return compact


def _extract_deferred_policy_metadata(path: str) -> dict[str, str]:
    content = Path(path).read_text(encoding="utf-8")
    fields: dict[str, str] = {}
    for line in content.splitlines():
        for field_name, pattern in _DEFERRED_POLICY_PATTERNS.items():
            if field_name in fields:
                continue
            match = pattern.match(line)
            if match:
                fields[field_name] = _normalize_metadata_value(match.group(1))
    return fields


def _validate_deferred_policy_metadata() -> list[str]:
    return _validate_deferred_policy_metadata_with_today(date.today())


def _parse_iso_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _validate_deferred_policy_metadata_with_today(today: date) -> list[str]:
    failures: list[str] = []
    values_by_path: dict[str, dict[str, str]] = {}

    for path in _DEFERRED_POLICY_DOCS:
        try:
            values = _extract_deferred_policy_metadata(path)
        except OSError as exc:
            failures.append(f"Unable to read deferred-policy metadata from {path}: {exc}")
            continue
        values_by_path[path] = values
        missing = [field for field in _DEFERRED_POLICY_FIELDS if field not in values]
        if missing:
            failures.append(
                f"{path} is missing deferred-policy metadata fields: {', '.join(missing)}."
            )

    if failures:
        return failures

    baseline_path = _DEFERRED_POLICY_DOCS[0]
    baseline = values_by_path[baseline_path]

    for path in _DEFERRED_POLICY_DOCS[1:]:
        current = values_by_path[path]
        for field in _DEFERRED_POLICY_FIELDS:
            expected = baseline[field]
            actual = current[field]
            if actual != expected:
                failures.append(
                    "Deferred-policy metadata mismatch for "
                    f"{field}: {baseline_path}='{expected}' != {path}='{actual}'."
                )

    if failures:
        return failures

    review_date_raw = baseline["review_date"]
    review_date = _parse_iso_date(review_date_raw)
    if review_date is None:
        failures.append(
            "Deferred-policy metadata review date must be ISO format YYYY-MM-DD; "
            f"found '{review_date_raw}' in {baseline_path}."
        )
        return failures
    if review_date < today:
        failures.append(
            "Deferred-policy review date is stale: "
            f"{review_date_raw} < {today.isoformat()}. "
            "Update review-date metadata consistently across canonical governance docs."
        )

    return failures


def _extract_prompt_packets(path: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    content = Path(path).read_text(encoding="utf-8")
    completed: list[tuple[int, str]] = []
    recommended: list[tuple[int, str]] = []

    for line in content.splitlines():
        match = _PROMPT_PACKET_PATTERN.match(line)
        if not match:
            continue
        packet_number = int(match.group(1))
        state = match.group(2).lower()
        prompt_id = match.group(3).strip()
        if state == "completed":
            completed.append((packet_number, prompt_id))
        elif state == "recommended now":
            recommended.append((packet_number, prompt_id))

    completed.sort(key=lambda item: item[0])
    recommended.sort(key=lambda item: item[0])
    return completed, recommended


def _validate_prompt_routing_window(plan_path: str, recent_window: int) -> list[str]:
    failures: list[str] = []

    if recent_window < 1:
        return ["Prompt-window guardrail requires --prompt-window to be >= 1."]

    try:
        completed, recommended = _extract_prompt_packets(plan_path)
    except OSError as exc:
        return [f"Unable to read prompt execution plan from {plan_path}: {exc}"]

    if not completed:
        failures.append(
            f"{plan_path} does not contain any '(completed)' packet entries for routing checks."
        )
        return failures
    if not recommended:
        failures.append(
            f"{plan_path} does not contain a '(recommended now)' packet entry for routing checks."
        )
        return failures
    if len(recommended) > 1:
        failures.append(
            f"{plan_path} has {len(recommended)} '(recommended now)' packet entries; expected 1."
        )

    recent_completed = completed[-recent_window:]
    packets_by_prompt: dict[str, list[int]] = {}
    for packet_number, prompt_id in recent_completed:
        packets_by_prompt.setdefault(prompt_id, []).append(packet_number)

    for recommended_packet, recommended_prompt in recommended:
        repeated_packets = packets_by_prompt.get(recommended_prompt)
        if repeated_packets:
            failures.append(
                "Routing anti-loop guardrail failed: recommended prompt "
                f"`{recommended_prompt}` (Packet {recommended_packet}) repeats inside the "
                f"last {recent_window} completed packets ({', '.join(str(n) for n in repeated_packets)})."
            )

    return failures


def main() -> int:
    p = argparse.ArgumentParser(description="Enforce docs and prompt-routing guardrails.")
    p.add_argument("--base", default="", help="Base git ref/SHA (e.g. PR base sha).")
    p.add_argument("--head", default="HEAD", help="Head git ref/SHA (default: HEAD).")
    p.add_argument(
        "--worktree",
        action="store_true",
        help="Diff base against the current working tree instead of a head SHA (local smoke).",
    )
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Run only deferred-policy metadata consistency checks.",
    )
    p.add_argument(
        "--routing-only",
        action="store_true",
        help="Run only prompt-routing anti-loop checks.",
    )
    p.add_argument(
        "--prompt-plan",
        default=_PROMPT_EXECUTION_PLAN_DOC,
        help=f"Prompt execution plan path (default: {_PROMPT_EXECUTION_PLAN_DOC}).",
    )
    p.add_argument(
        "--prompt-window",
        type=int,
        default=_DEFAULT_PROMPT_WINDOW,
        help=f"Recent completed-packet window for repeat detection (default: {_DEFAULT_PROMPT_WINDOW}).",
    )
    p.add_argument(
        "--today",
        default="",
        help="Override current date for deferred-policy freshness checks (YYYY-MM-DD).",
    )
    args = p.parse_args()

    if args.metadata_only and args.routing_only:
        p.error("--metadata-only and --routing-only are mutually exclusive.")

    changed: list[str] = []
    run_path_guardrails = not (args.metadata_only or args.routing_only)

    today_override = args.today.strip()
    if today_override:
        parsed_today = _parse_iso_date(today_override)
        if parsed_today is None:
            p.error("--today must be an ISO date in YYYY-MM-DD format.")
        effective_today = parsed_today
    else:
        effective_today = date.today()

    if run_path_guardrails:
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

    failures: list[str] = []

    if run_path_guardrails:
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

    if not args.routing_only:
        failures.extend(_validate_deferred_policy_metadata_with_today(effective_today))
    if not args.metadata_only:
        failures.extend(_validate_prompt_routing_window(args.prompt_plan, args.prompt_window))

    if failures:
        print("[guardrails] FAILED", file=sys.stderr)
        for msg in failures:
            print(f"- {msg}", file=sys.stderr)
        return 1

    print("[guardrails] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
