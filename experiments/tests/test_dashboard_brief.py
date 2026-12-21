"""The session brief of tools/dashboard.py: parsing functions on small made-up inputs."""
import datetime as dt
import importlib.util
import pathlib
import unittest

TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "dashboard.py"
spec = importlib.util.spec_from_file_location("dashboard", TOOL)
dash = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dash)

SCOPE = """# Scope
- **Last reviewed with the author:** 2026-12-01, a refresh (Claude)
- **Covers decisions up to:** research log entry of 2026-12-02 ("Second entry")
"""
LOG = """# Log
## 2026-12-04 - Newest (Claude)
Author: "do the newest thing". More text.
## 2026-12-03 - Middle (Codex)
No mention here, only a long plain first line of text.
## 2026-12-02 - Second entry (Claude)
Author: "old".
## 2026-12-01 - Oldest (Claude)
text
"""
BOARD = """## Side projects: current status

- **Alpha** _(status 2026-12-05)_ — First sentence. Second sentence.

## Tasks
- [ ] **Old task** _(owner: author · added 2026-11-01)_
  - [ ] nested item since 2026-12-08
- [x] **Done task** since 2026-11-01
- [ ] **No date task**
"""


class TestBrief(unittest.TestCase):
    def test_scope_warns_when_old(self):
        out = dash.brief_scope(SCOPE, dt.date(2026, 12, 20))
        self.assertIn("WARNING: review is 19 days old", out)
        self.assertIn("- Covers decisions up to: research log entry of 2026-12-02 (\"Second entry\")", out)
        self.assertFalse(any("WARNING" in l for l in dash.brief_scope(SCOPE, dt.date(2026, 12, 5))))

    def test_scope_unparseable(self):
        with self.assertRaises(ValueError):
            dash.brief_scope("nothing here", dt.date(2026, 12, 5))

    def test_log_entries_above_coverage(self):
        out = dash.brief_log(LOG, SCOPE)
        self.assertEqual(out[0], "2 entries")
        self.assertIn("L2 2026-12-04 - Newest", out[1])
        self.assertIn("Author:", out[1])
        self.assertIn("L4 2026-12-03 - Middle", out[2])
        self.assertIn("No mention here", out[2])  # no "author": first 160 characters
        self.assertFalse(any("Second entry" in l for l in out))

    def test_log_fallback_by_date(self):
        out = dash.brief_log(LOG, SCOPE.replace("Second entry", "Missing"))
        self.assertIn("not found", out[0])
        self.assertEqual(sum(l.startswith("- L") for l in out), 3)  # 12-02 or later

    def test_board(self):
        out = dash.brief_board(BOARD, dt.date(2026, 12, 20))
        self.assertIn("- Alpha (2026-12-05): First sentence", out)
        self.assertIn("Open items: 3", out)
        old = next(l for l in out if "Old task" in l)
        self.assertIn("[author]", old)
        self.assertIn("49d STALE", old)
        nested = next(l for l in out if "nested item" in l)
        self.assertIn("12d", nested)
        self.assertNotIn("STALE", nested)
        self.assertFalse(any("Done task" in l for l in out))


if __name__ == "__main__":
    unittest.main()
