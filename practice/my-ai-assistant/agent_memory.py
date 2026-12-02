"""Lesson 12: local, offline memory demonstration (not a production store)."""

from __future__ import annotations

import argparse

import json

from dataclasses import dataclass

from pathlib import Path

DEFAULT_PATH = Path(".lesson12") / "memory_demo.json"

MAX_RECORDS = 10

VALID_ROLES = {"user", "assistant"}

@dataclass

class RunState:

    status: str = "NOT_RUN"

    step_count: int = 0

class MemoryStore:

    def __init__(self, path: Path):

        self.path = Path(path)

    def load(self) -> list[dict[str, str]]:

        if not self.path.exists():

            return []

        try:

            value = json.loads(self.path.read_text(encoding="utf-8"))

        except (OSError, UnicodeError, json.JSONDecodeError) as exc:

            raise ValueError("메모리 파일을 읽거나 해석할 수 없습니다.") from exc

        if not isinstance(value, list) or len(value) > MAX_RECORDS or any(

            not isinstance(row, dict)

            or set(row) != {"role", "text"}

            or not isinstance(row["role"], str)

            or row["role"] not in VALID_ROLES

            or not isinstance(row.get("text"), str)

            or not row["text"].strip()

            or len(row["text"]) > 500

            for row in value

        ):

            raise ValueError("메모리 파일의 데이터 구조가 올바르지 않습니다.")

        try:

            for row in value:

                row["text"].encode("utf-8")

        except UnicodeEncodeError as exc:

            raise ValueError("메모리 파일에 UTF-8로 저장할 수 없는 문자가 있습니다.") from exc

        return value

    def add(self, role: str, text: str) -> int:

        text = text.strip()

        if not isinstance(role, str) or role not in VALID_ROLES or not (1 <= len(text) <= 500):

            raise ValueError("역할 또는 메시지 길이가 올바르지 않습니다.")

        rows = self.load()

        rows.append({"role": role, "text": text})

        rows = rows[-MAX_RECORDS:]

        payload = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")

        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.path.write_bytes(payload)

        return len(rows)

    def clear(self) -> None:

        self.load()

        self.path.unlink(missing_ok=True)

def main() -> int:

    parser = argparse.ArgumentParser(description="Lesson 12 offline memory")

    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)

    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add")

    add.add_argument("--role", required=True, choices=sorted(VALID_ROLES))

    add.add_argument("--text", required=True)

    commands.add_parser("list")

    commands.add_parser("clear")

    commands.add_parser("state-demo")

    args = parser.parse_args()

    store = MemoryStore(args.path)

    state = RunState()

    try:

        if args.command == "add":

            count = store.add(args.role, args.text)

            print(f"[MEMORY] saved=1; retained={count}")

        elif args.command == "list":

            rows = store.load()

            print(f"[MEMORY] count={len(rows)}")

            for index, row in enumerate(rows, 1):

                print(f"[{index}] {row['role']}: {row['text']}")

        elif args.command == "clear":

            if args.path != DEFAULT_PATH or args.path.resolve() != Path.cwd() / DEFAULT_PATH:

                raise ValueError("clear는 기본 실습 파일 경로만 허용합니다.")

            store.clear()

            print("[MEMORY] cleared")

        elif args.command == "state-demo":

            state.step_count += 1

            state.status = "COMPLETED"

            print(f"[STATE] status={state.status}; step_count={state.step_count}")

            print("[STATE] 현재 실행의 값이며 디스크에 저장하지 않았습니다.")

    except (ValueError, OSError) as exc:

        print(f"[ERROR] {exc}")

        return 2

    return 0

if __name__ == "__main__":

    raise SystemExit(main())