"""Check the 36 expected first responses against a private 12-learner roster."""

import argparse
from collections import Counter
from datetime import datetime
from itertools import permutations
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, unquote, urlsplit

from export_game_observations import question_id
from prepare_game_dataset import candidate_questions


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROSTER = ROOT / ".runtime" / "bubble-pilot-roster.json"
DEFAULT_BACKEND_ENV = ROOT.parent / "AlgoVenture_Backend" / ".env"
LEARNER_ROLE = 2
ACTIVE_STATUS = 0
EXERCISES = {
    "A": "bubble-short-v1",
    "B": "bubble-duplicates-v1",
    "C": "bubble-mixed-v1",
}
ORDERS = {
    f"P{index:02}": "".join(order)
    for index, order in enumerate(
        (order for order in permutations(EXERCISES) for _ in range(2)), 1
    )
}
EXPECTED = len(ORDERS) * len(EXERCISES)

# Use the first move, not the first correct move. A correction after a wrong
# move must never turn that attempt's opening label into a success.
ATTEMPTS = """
    SELECT a.user_id, a.client_attempt_id, a.started_at,
           a.metadata::jsonb->>'exerciseId', opening.evaluation
    FROM learning_attempts a
    LEFT JOIN LATERAL (
        SELECT i.evaluation::jsonb evaluation
        FROM learning_interactions i
        WHERE i.user_id = a.user_id AND i.client_attempt_id = a.client_attempt_id
          AND i.kind = 'move'
        ORDER BY i.sequence_no
        LIMIT 1
    ) opening ON true
    WHERE a.user_id = ANY(%s)
      AND a.lesson_id = 'bubble'
      AND a.started_at >= %s AND (%s::timestamptz IS NULL OR a.started_at < %s)
      AND a.metadata::jsonb->>'engineVersion' = 'bubble-v1'
      AND a.metadata::jsonb->>'source' = 'map'
      AND a.metadata::jsonb->>'activity' = 'supplementary'
      AND a.metadata::jsonb->>'recommendationId' IS NULL
      AND a.metadata::jsonb->>'exerciseId' = ANY(%s)
    ORDER BY a.started_at, a.client_attempt_id
"""


def create_roster(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump({slot: "" for slot in ORDERS}, output, indent=2)
        output.write("\n")
    print(f"Đã tạo danh sách riêng: {path}")
    for slot, order in ORDERS.items():
        print(f"{slot}  {' → '.join(order)}")


def read_roster(path):
    roster = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(roster, dict) or roster.keys() != ORDERS.keys():
        raise ValueError("Danh sách phải có đủ các suất P01 đến P12.")
    normalized = {}
    for slot in ORDERS:
        email = roster[slot]
        if not isinstance(email, str):
            raise ValueError(f"{slot}: cần điền email của tài khoản Learner.")
        email = email.strip().lower()
        if email.count("@") != 1 or not all(email.split("@")) or any(c.isspace() for c in email):
            raise ValueError(f"{slot}: cần điền email của tài khoản Learner.")
        normalized[slot] = email
    if len(set(normalized.values())) != len(ORDERS):
        raise ValueError("Mỗi suất phải dùng một tài khoản Learner khác nhau.")
    return normalized


def parse_time(value):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Dùng ISO 8601, ví dụ 2026-11-16T15:00:00+07:00.") from error
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("Cần ghi múi giờ, ví dụ +07:00.")
    return parsed


def database_settings(path):
    import certifi

    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if sep:
            values[name.strip()] = value
    if not all(values.get(name) for name in ("DB_URL", "DB_USER", "DB_PASSWORD")):
        raise ValueError("Cần DB_URL, DB_USER và DB_PASSWORD trong file .env của Backend.")
    jdbc_url = values["DB_URL"]
    if not jdbc_url.startswith("jdbc:postgresql://"):
        raise ValueError("DB_URL phải là URL JDBC PostgreSQL.")
    url = urlsplit(jdbc_url.removeprefix("jdbc:"))
    if not url.hostname or not url.path.lstrip("/") or url.username or url.password:
        raise ValueError("DB_URL cần host và database. Đặt thông tin đăng nhập ở DB_USER và DB_PASSWORD.")
    params = parse_qs(url.query)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    settings = dict(host=url.hostname, port=url.port or 5432, dbname=unquote(url.path[1:]),
                    user=values["DB_USER"], password=values["DB_PASSWORD"], connect_timeout=10)
    if local:
        settings["sslmode"] = params.get("sslmode", ["prefer"])[0]
    else:
        settings.update(sslmode="verify-full", sslrootcert=certifi.where())
    channel_binding = params.get("channelBinding")
    if channel_binding:
        settings["channel_binding"] = channel_binding[0]
    return settings


def opening_result(evaluation, expected_question):
    if (not isinstance(evaluation, dict) or evaluation.get("opportunity") != 1
            or evaluation.get("firstResponse") is not True or evaluation.get("serverVerified") is not True
            or evaluation.get("kcId") != "bubble.next_swap.v1" or type(evaluation.get("correct")) is not bool):
        return None
    try:
        actual_question = question_id(evaluation["before"])
    except (KeyError, TypeError):
        return None
    if actual_question != expected_question:
        return None
    return evaluation["correct"]


def read_logs(conn, roster, since, until):
    with conn.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '25s'")
        cursor.execute("SHOW transaction_read_only")
        if cursor.fetchone()[0] != "on":
            raise ValueError("Kiểm tra cần giao dịch chỉ đọc.")
        cursor.execute(
            "SELECT id, lower(email), role, status FROM app_users WHERE lower(email) = ANY(%s)",
            (list(roster.values()),),
        )
        accounts = {email: (uid, role, status) for uid, email, role, status in cursor.fetchall()}
        learners = [uid for uid, role, status in accounts.values()
                    if role == LEARNER_ROLE and status == ACTIVE_STATUS]
        cursor.execute(ATTEMPTS, (learners, since, until, until, list(EXERCISES.values())))
        return accounts, cursor.fetchall()


def summarize(roster, accounts, attempts, questions):
    slots = {}
    by_uid = {}
    for slot, email in roster.items():
        account = accounts.get(email)
        if account is None:
            note = "Chưa tìm thấy tài khoản"
        elif account[1:] != (LEARNER_ROLE, ACTIVE_STATUS):
            note = "Tài khoản phải là Learner đang hoạt động"
        else:
            note = ""
            by_uid[account[0]] = slot
        slots[slot] = dict(valid={}, invalid=Counter(), repeat=0, note=note)

    for uid, attempt_id, started_at, exercise, evaluation in attempts:
        slot = slots[by_uid[uid]]
        correct = opening_result(evaluation, questions[exercise])
        if correct is None:
            slot["invalid"][exercise] += 1
        elif exercise in slot["valid"]:
            slot["repeat"] += 1
        else:
            slot["valid"][exercise] = (started_at, attempt_id, correct)
    return slots


def print_report(slots):
    print("Suất | Thứ tự giao | A | B | C | Thứ tự ghi nhận / Ghi chú")
    print("-----|-------------|---|---|---|---------------------------")
    successes = Counter()
    for name, expected in ORDERS.items():
        slot = slots[name]
        labels = []
        for exercise in EXERCISES.values():
            if exercise in slot["valid"]:
                successes[exercise] += 1
                labels.append("Đúng" if slot["valid"][exercise][2] else "Sai")
            elif slot["invalid"][exercise]:
                labels.append("Thiếu mở đầu")
            else:
                labels.append("Thiếu")
        order = " → ".join(letter for letter, _ in sorted(
            ((letter, slot["valid"][exercise]) for letter, exercise in EXERCISES.items()
             if exercise in slot["valid"]), key=lambda item: item[1][:2]
        ))
        notes = [order or "—"]
        if len(slot["valid"]) == len(EXERCISES) and order.replace(" → ", "") != expected:
            notes.append("lệch thứ tự")
        if slot["repeat"]:
            notes.append(f"{slot['repeat']} lượt chơi thêm")
        if slot["note"]:
            notes.append(slot["note"])
        print(f"{name} | {' → '.join(expected)} | {' | '.join(labels)} | {'; '.join(notes)}")
    total = sum(successes.values())
    print()
    print(" · ".join(f"{letter}: {successes[exercise]}/{len(ORDERS)}" for letter, exercise in EXERCISES.items()))
    print(f"{'ĐỦ' if total == EXPECTED else 'CHƯA ĐỦ'}: {total}/{EXPECTED} log mở đầu.")
    return 0 if total == EXPECTED else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-roster", action="store_true", help="Tạo mẫu trống, không ghi đè file cũ")
    parser.add_argument("--roster", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--backend-env", type=Path, default=DEFAULT_BACKEND_ENV)
    parser.add_argument("--since", type=parse_time, help="Thời điểm bắt đầu đợt, tính cả mốc này")
    parser.add_argument("--until", type=parse_time, help="Thời điểm kết thúc, không tính lượt bắt đầu từ mốc này")
    args = parser.parse_args(argv)
    if args.init_roster:
        try:
            create_roster(args.roster)
        except FileExistsError:
            parser.error("File danh sách đã tồn tại. Giữ lại file hoặc chọn --roster khác.")
        return 0
    if args.since is None or (args.until is not None and args.until <= args.since):
        parser.error("Đặt --since và nếu dùng --until thì mốc kết thúc phải sau mốc bắt đầu.")
    try:
        import psycopg
    except ImportError:
        parser.error("Cài dependency: python -m pip install -r research/requirements-pilot.txt")
    try:
        roster = read_roster(args.roster)
        catalog_path = Path(__file__).with_name("bubble-candidates.json")
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        questions = {row["id"]: row["questionId"] for row in candidate_questions(catalog)}
        if not set(EXERCISES.values()).issubset(questions):
            raise ValueError("Catalog hiện tại thiếu bài trong kế hoạch Bubble.")
        with psycopg.connect(**database_settings(args.backend_env)) as conn:
            conn.read_only = True
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            accounts, attempts = read_logs(conn, roster, args.since, args.until)
    except OSError:
        parser.error("Không đọc được danh sách hoặc cấu hình Backend. Kiểm tra đường dẫn.")
    except psycopg.Error as error:
        parser.error(f"Không đọc được DB (SQLSTATE {error.sqlstate or 'n/a'}). Kiểm tra kết nối và .env.")
    except (json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    return print_report(summarize(roster, accounts, attempts, questions))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
