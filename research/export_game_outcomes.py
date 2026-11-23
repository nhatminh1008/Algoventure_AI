"""Export one pseudonymous record per normal learner attempt using a read-only snapshot."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hmac
import json
from pathlib import Path
import secrets
import subprocess
import tempfile

from prepare_game_dataset import learner_split

LEVELS = ("easy", "medium", "hard")
SELECTABLE = {"bubble", "selection", "insertion", "merge", "quick", "linear", "binary",
              "stack-mixed", "queue-mixed", "graph-basics", "bfs", "dfs", "dijkstra"}
SINGLE = {"stack-push", "stack-pop", "stack-peek", "queue-enqueue", "queue-dequeue", "queue-peek"}
LINKED = {"linked-list", "linked-traversal", "linked-search", "linked-insertion", "linked-deletion", "linked-reversal"}
COURSES = {"matrix", "matrix-transpose", "matrix-spiral", "matrix-bfs", "matrix-dfs", "tree-basics",
           "tree-bfs", "tree-dfs", "bst-search", "bst-insert", "bst-delete"}
TERMINAL = {"completed", "timed_out", "abandoned"}


def unit(row):
    lesson = row["lesson"]
    if lesson in SELECTABLE:
        return "selectable_difficulty", None
    if lesson in SINGLE:
        return "single_stage", 1
    if lesson in LINKED:
        return "sequential_stage", row["stage"]
    if lesson in COURSES:
        if row["course"] and row["mapStage"] in (1, 2, 3):
            return "sequential_stage", row["mapStage"]
        if row["challenge"] and not row["course"]:
            return ("whole_course" if row["source"] == "map" else "assigned_course"), None
        return "unknown_course_unit", None
    return "unknown", None


def exclusion(row, curriculum):
    if row["qa"] or row["guest"] or row["role"] not in ("learner", "2"):
        return "qa_guest_or_nonlearner"
    if row["lesson"] not in curriculum or row["mode"] != "play" or row["activity"] not in (None, "minigame"):
        return "outside_normal_gameplay"
    if row["source"] == "map" and row["assignment"] is None:
        return None
    if row["source"] == "classroom" and row["assignment"] and row["recipient"]:
        return None
    return "invalid_source_or_recipient"


def within_issued_time(row, active_ms):
    if type(active_ms) is not int or active_ms < 0 or not row["issuedAt"] or not row["lastReceived"]:
        return False
    wall = (datetime.fromisoformat(row["lastReceived"]) - datetime.fromisoformat(row["issuedAt"])).total_seconds()
    return 0 <= wall and active_ms <= wall * 1000 + 1000


def expired_under_current_rule(active_ms, seconds, mistakes):
    penalty = (0, 5, 15, 35, 75, 155)[min(mistakes, 5)]
    return active_ms * 100 + seconds * 1000 * penalty >= seconds * 1000 * 100


def historic_clock(row, play_unit):
    """Corroboration under the current rule, never proof of a missing historical rule version."""
    active, limit, elapsed = row["activeMs"], row["limitSeconds"], row["elapsedMs"]
    if (play_unit not in ("selectable_difficulty", "single_stage", "sequential_stage")
            or row["boundaries"] or row["ungraded"] or row["pauses"] or not row["validPauses"]
            or row["reportedTimingVersion"] not in (None, 1)
            or any(type(x) is not int for x in (active, limit, elapsed, row["mistakes"]))
            or limit <= 0 or not 0 <= row["pausedMs"] <= elapsed
            or not 0 <= active <= elapsed - row["pausedMs"] + 1000 or not within_issued_time(row, active)):
        return None
    if row["stageLimits"]:
        stage = row["mapStage"]
        if (not row["course"] or type(stage) is not int or not isinstance(row["stageLimits"], list)
                or not 1 <= stage <= len(row["stageLimits"]) or row["stageLimits"][stage - 1] != limit):
            return None
    return expired_under_current_rule(active, limit, row["mistakes"])


def evidence(row, play_unit):
    status = row["status"]
    if not row["eventIntegrity"]:
        return "unlabelled", "event_integrity"
    if status not in TERMINAL:
        return "unlabelled", "in_progress"
    if (row["lastKind"] != status or not row["lastAt"]
            or datetime.fromisoformat(row["lastAt"]) < datetime.fromisoformat(row["started"])):
        return "unlabelled", "invalid_terminal"
    if status == "abandoned":
        return "unlabelled", "reported_abandonment"
    if not row["challenge"]:
        return "unlabelled", "no_matching_issued_challenge"
    if status == "completed" and (row["legacyStars"] == 0 or row["goalVerified"] is False):
        return "unlabelled", "conflicting_pass_evidence"
    outcome = row["outcome"]
    if outcome is not None:
        if (not isinstance(outcome, dict) or type(outcome.get("schemaVersion")) is not int
                or outcome["schemaVersion"] != 1 or outcome.get("status") != status
                or type(outcome.get("verified")) is not bool or not isinstance(outcome.get("evidence"), str)):
            return "unlabelled", "incompatible_terminal_contract"
        expected = "issued_completion_replay" if status == "completed" else "issued_timeout_replay"
        if outcome["verified"] and outcome["evidence"] != expected:
            return "unlabelled", "incompatible_terminal_contract"
        return ("verified" if outcome["verified"] else "unlabelled"), outcome["evidence"]
    if row["engine"] == "bubble-v1" and row["lesson"] == "bubble":
        # Bubble's upload handler validates both terminal kinds against its board and clock.
        # Unlike gameplay-v1 its elapsedMs is active time and must stay fixed while paused.
        limit = row["limitSeconds"]
        if (row["pauses"] or row["pausedMs"] or not row["validPauses"] or row["unverifiedMoves"]
                or type(limit) is not int or limit <= 0 or row["reportedTimingVersion"] not in (None, 1)
                or not within_issued_time(row, row["elapsedMs"])
                or expired_under_current_rule(row["elapsedMs"], limit, row["mistakes"]) != (status == "timed_out")):
            return "unlabelled", "insufficient_or_conflicting_clock_evidence"
        return "verified", "legacy_bubble_terminal_replay"
    if row["engine"] != "gameplay-v1" or row["lesson"] == "bubble":
        return "unlabelled", "unsupported_engine"
    if status == "completed":
        if row["terminalScore"] or (row["legacyStars"] or 0) > 0:
            return "verified", "legacy_official_score"
        if row["receiptMatch"] is not None:
            return "verified", "legacy_official_receipt"
        if not row["goalVerified"]:
            return "unlabelled", "missing_pass_evidence"
    expired = historic_clock(row, play_unit)
    if expired is not None and expired == (status == "timed_out"):
        return "corroborated", "historical_clock_current_rule"
    if (row["validPauses"] and type(row["activeMs"]) is int and type(row["elapsedMs"]) is int and row["pausedMs"] > 0
            and row["activeMs"] > row["elapsedMs"] - row["pausedMs"] + 1000):
        return "unlabelled", "active_time_exceeds_unpaused_elapsed"
    return "unlabelled", "insufficient_or_conflicting_clock_evidence"


def counts(rows):
    return dict(attempts=len(rows), learners=len({r["learnerId"] for r in rows}),
                statuses=dict(Counter(r["status"] for r in rows)),
                evidenceTiers=dict(Counter(r["evidenceTier"] for r in rows)))


def export(rows, key, curriculum):
    def pseudonym(kind, value):
        return hmac.digest(key, f"{kind}:{value}".encode(), "sha256").hex() if value is not None else None

    result, excluded = [], Counter()
    for row in rows:
        reason = exclusion(row, curriculum)
        if reason:
            excluded[reason] += 1
            continue
        play_unit, stage = unit(row)
        tier, basis = evidence(row, play_unit)
        labelled = tier != "unlabelled"
        result.append(dict(
            learnerId=pseudonym("learner", row["user"]), attemptId=pseudonym("attempt", row["attempt"]),
            challengeId=pseudonym("challenge", row["challenge"]), assignmentId=pseudonym("assignment", row["assignment"]),
            lessonId=row["lesson"], source=row["source"], engineVersion=row["engine"], playUnit=play_unit,
            stage=stage, difficulty=row["difficulty"], sortOrder=row["sortOrder"], startedAt=row["started"],
            receivedAt=row["received"], terminalAt=row["lastAt"] if row["status"] in TERMINAL else None,
            terminalReceivedAt=row["lastReceived"] if row["status"] in TERMINAL else None,
            status=row["status"], evidenceTier=tier, evidence=basis,
            verifiedPassed=(row["status"] == "completed") if tier == "verified" else None,
            researchPassed=(row["status"] == "completed") if labelled else None,
            issuedTimeLimitSeconds=row["limitSeconds"], reportedTimingVersion=row["reportedTimingVersion"],
            reportedElapsedMs=row["elapsedMs"], reportedActiveMs=row["activeMs"],
            pausedClockMs=row["pausedMs"],
            verifiedMistakes=row["mistakes"], receiptMatch={1: "attempt", 2: "unique_challenge"}.get(row["receiptMatch"]),
            ambiguousReceipt=row["ambiguousReceipt"], outcomeSchemaVersion=(
                row["outcome"].get("schemaVersion") if isinstance(row["outcome"], dict) else None)))
    if len({(r["learnerId"], r["attemptId"]) for r in result}) != len(result):
        raise ValueError("Duplicate attempt in the export")
    result.sort(key=lambda r: (datetime.fromisoformat(r["startedAt"]), r["learnerId"], r["attemptId"]))
    first_win = {}
    for row in result:
        if row["playUnit"] == "selectable_difficulty" and row["difficulty"] == "easy" and row["verifiedPassed"] is True:
            pair = row["learnerId"], row["lessonId"]
            end = datetime.fromisoformat(row["terminalAt"])
            first_win[pair] = min(end, first_win.get(pair, end))
    for row in result:
        prior = first_win.get((row["learnerId"], row["lessonId"]))
        row["afterEasyPass"] = bool(row["playUnit"] == "selectable_difficulty"
                                    and row["difficulty"] in ("medium", "hard") and prior is not None
                                    and prior <= datetime.fromisoformat(row["startedAt"]))
        row["learnerSplit"] = learner_split(42, row["learnerId"])
    cohort = [r for r in result if r["afterEasyPass"] and r["researchPassed"] is not None]
    issued_terminals = [r for r in result if r["afterEasyPass"] and r["challengeId"]
                        and r["status"] in ("completed", "timed_out")]
    return result, dict(schemaVersion=1, predictionTarget="attempt_pass", **counts(result),
                        evidenceReasons=dict(Counter(r["evidence"] for r in result)),
                        receiptMatches=dict(Counter(r["receiptMatch"] for r in result if r["receiptMatch"])),
                        excluded=dict(excluded), bySource={src: counts([r for r in result if r["source"] == src])
                                                           for src in ("map", "classroom")},
                        afterEasyReported=counts(issued_terminals), afterEasyPass=counts(cohort),
                        afterEasyVerified=counts([r for r in cohort if r["verifiedPassed"] is not None]),
                        afterEasyBySplit={s: counts([r for r in cohort if r["learnerSplit"] == s])
                                          for s in ("train", "validation", "test")},
                        coverage={k: dict(allAttempts=counts([r for r in result if r["lessonId"] == k]),
                                          afterEasy={d: counts([r for r in cohort if r["lessonId"] == k and r["difficulty"] == d])
                                                     for d in ("medium", "hard")}) for k in sorted(curriculum)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psql", default="psql")
    parser.add_argument("--curriculum", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this snapshot")
    parser.add_argument("--key-file", type=Path, help="Existing 32-byte pseudonym key for stable learner splits")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    key = args.key_file.read_bytes() if args.key_file else secrets.token_bytes(32)
    if len(key) != 32:
        parser.error("Expected a 32-byte pseudonym key")
    curriculum = {lesson[0] for topic in json.loads(args.curriculum.read_text(encoding="utf-8")) for lesson in topic["lessons"]}
    cmd = [args.psql, "-X", "-w", "-qAt", "-v", "ON_ERROR_STOP=1", "-f", str(Path(__file__).with_suffix(".sql"))]
    query = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=90)
    if query.returncode:
        raise RuntimeError("Read-only PostgreSQL export failed; check PG* connection settings and schema")
    records = (json.loads(line) for line in query.stdout.splitlines() if line)
    snapshot_at = next(records)["snapshotAt"]
    attempts, report = export(records, key, curriculum)
    report["snapshotAt"] = snapshot_at
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp) / "snapshot"
        folder.mkdir()
        if not args.key_file:
            (folder / "pseudonym.key").write_bytes(key)
        (folder / "attempts.jsonl").write_text("".join(json.dumps(row) + "\n" for row in attempts), encoding="utf-8")
        (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        folder.rename(args.output)
    print(json.dumps({k: report[k] for k in ("attempts", "learners", "evidenceTiers", "afterEasyPass")}))


if __name__ == "__main__":
    main()
