import io

import json

import tempfile

import unittest

from contextlib import redirect_stdout

from pathlib import Path

from unittest.mock import patch

from agent_memory import MAX_RECORDS, MemoryStore, RunState, main

class MemoryStoreTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.path = Path(self.temp.name) / "memory.json"

        self.store = MemoryStore(self.path)

    def test_missing_file_returns_empty(self):

        self.assertEqual(self.store.load(), [])

    def test_reopen_restores_record(self):

        self.store.add("user", "익명 학습 질문")

        reopened = MemoryStore(self.path)

        self.assertEqual(

            reopened.load(),

            [{"role": "user", "text": "익명 학습 질문"}],

        )

    def test_limit_keeps_last_ten(self):

        for i in range(12):

            self.store.add("user", f"message-{i}")

        rows = self.store.load()

        self.assertEqual(len(rows), MAX_RECORDS)

        self.assertEqual(rows[0]["text"], "message-2")

    def test_empty_message_rejected(self):

        with self.assertRaises(ValueError):

            self.store.add("user", " ")

    def test_unknown_role_rejected(self):

        with self.assertRaises(ValueError):

            self.store.add("system", "허용하지 않는 역할")

    def test_corrupt_json_is_not_silently_reset(self):

        self.path.write_text("{broken", encoding="utf-8")

        with self.assertRaises(ValueError):

            self.store.load()

    def test_clear_removes_file(self):

        self.store.add("user", "sample")

        self.store.clear()

        self.assertEqual(self.store.load(), [])

        self.assertFalse(self.path.exists())

    def test_invalid_persisted_records_are_preserved(self):

        cases = [[{"role": role, "text": "sample"}] for role in ([], {}, 1, None)]

        cases += [[{"role": "user", "text": text}] for text in (" ", "x" * 501, "\ud800")]

        cases.append([{"role": "user", "text": "sample"}] * (MAX_RECORDS + 1))

        for rows in cases:

            with self.subTest(rows=rows):

                original = json.dumps(rows).encode("utf-8")

                self.path.write_bytes(original)

                with self.assertRaises(ValueError):

                    self.store.add("user", "new record")

                self.assertEqual(self.path.read_bytes(), original)

    def test_message_length_limit(self):

        self.store.add("user", "x" * 500)

        with self.assertRaises(ValueError):

            self.store.add("user", "x" * 501)

        self.assertEqual(len(self.store.load()), 1)

    def test_clear_preserves_invalid_file(self):

        original = b"unrelated file"

        self.path.write_bytes(original)

        with self.assertRaises(ValueError):

            self.store.clear()

        self.assertEqual(self.path.read_bytes(), original)

    def test_cli_clear_rejects_custom_path(self):

        self.store.add("user", "sample")

        original = self.path.read_bytes()

        with patch("sys.argv", ["agent_memory.py", "--path", str(self.path), "clear"]):

            with redirect_stdout(io.StringIO()):

                self.assertEqual(main(), 2)

        self.assertEqual(self.path.read_bytes(), original)

    def test_state_is_separate_from_memory(self):

        state = RunState()

        state.step_count += 1

        self.assertEqual(state.step_count, 1)

        self.assertEqual(self.store.load(), [])

if __name__ == "__main__":

    unittest.main()