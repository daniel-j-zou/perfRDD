"""The catalogue of data sources: quotes are checked and only valid author verdicts are stored."""
import copy
import importlib.util
import json
import pathlib
import tempfile
import unittest
from unittest import mock

TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "data_catalog.py"
spec = importlib.util.spec_from_file_location("data_catalog", TOOL)
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)

ROWS = [{"id": "a", "name": "Source A"}, {"id": "b", "name": "Source B"}]


class TestRecords(unittest.TestCase):
    def setUp(self):
        self.sources, self.considered = catalog.load("sources.json"), catalog.load("considered.json")

    def test_records_match_their_sources(self):
        self.assertEqual(catalog.check(self.sources, self.considered), [])

    def test_changed_quote_is_reported(self):
        changed = copy.deepcopy(self.sources)
        changed[0]["evidence"][0]["quote"] += " and something nobody wrote"
        problems = catalog.check(changed, self.considered)
        self.assertEqual(len(problems), 1)
        self.assertIn("quote not found", problems[0])


class TestSave(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name)
        for name, value in (("RECORDS", self.path), ("write", lambda *_: None), ("share", lambda text: text)):
            patch = mock.patch.object(catalog, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_keeps_the_authors_words(self):
        catalog.save(ROWS, [], {"a": {"verdict": "Disagree", "note": " An end is fine. "}})
        author, message = catalog.save(ROWS, [], {"b": {"verdict": "", "note": "Look at the outcome"}})
        self.assertEqual((author["a"]["verdict"], author["a"]["note"]), ("Disagree", "An end is fine."))
        self.assertEqual(json.loads((self.path / "author.json").read_text()), author)
        self.assertIn("Source B", message)
        author, _ = catalog.save(ROWS, [], {"a": {"verdict": "", "note": ""}})
        self.assertEqual(list(author), ["b"])

    def test_refuses_anything_else(self):
        for changes in ({}, {"x": {"verdict": "Agree"}}, {"a": {"verdict": "Maybe"}},
                        {"a": {"verdict": "Agree", "note": "n" * 4001}}):
            with self.assertRaises(ValueError):
                catalog.save(ROWS, [], changes)
        self.assertFalse((self.path / "author.json").exists())


if __name__ == "__main__":
    unittest.main()
