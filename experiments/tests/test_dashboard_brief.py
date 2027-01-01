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
DECISIONS_SCOPE = SCOPE.replace("2026-12-02", "2026-12-15").replace("Second entry", "Covered")
DECISIONS_LOG = """# Log
## 2026-12-22 - Paragraph form (Claude)
Author: "should we keep the hard trim?"

**Decision (author):** keep the hard trim, "yes,
keep it", in all settings.

## 2026-12-22 - Two bullets (Codex)
- **Decision (author):** first choice.
- For the plots we decided on blue.
- **Decision (author):** second choice
  over two lines.

## 2026-12-20 - Before the rule (Claude)
Author: "start the side track".

## 2026-12-18 - Older forms (Claude)
2. **Decision.** Proposition 3 states derivatives only.

**Author decisions (2026-12-18):**

- drop the level claim.
- keep the remark.

## 2026-12-15 - Covered (Claude)
**Decision (author):** not listed, the scope file covers it.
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
        self.assertTrue(out[1].startswith("Decision lines: 0 entries have one"))
        self.assertIn(f"Entries dated before {dash.DECISION_RULE_FROM} without one: 2;", out[1])
        self.assertIn("L2 2026-12-04 - Newest", out[2])
        self.assertIn("Author:", out[2])
        self.assertIn("L4 2026-12-03 - Middle", out[3])
        self.assertIn("No mention here", out[3])  # no "author": first 160 characters
        self.assertFalse(any("Second entry" in l for l in out))

    def test_log_decision_lines(self):
        out = dash.brief_log(DECISIONS_LOG, DECISIONS_SCOPE)
        self.assertEqual(out[0], "4 entries")
        # three entries carry a decision line; the 12-20 entry without one predates the rule
        self.assertEqual(out[1], "Decision lines: 3 entries have one (copied under the heading, with its"
                                 f" line number). Entries dated before {dash.DECISION_RULE_FROM} without"
                                 " one: 1; an author decision may sit in the body.")
        rows = out[2:]
        # paragraph form: wrapped lines are joined, the request line is not shown
        self.assertEqual(rows[0], "- L2 2026-12-22 - Paragraph form")
        self.assertEqual(rows[1], '    L5 Decision (author): keep the hard trim, "yes, keep it", in all settings.')
        # two bullets in one entry give two lines, and the agent's own choice is not one
        self.assertEqual(rows[2], "- L8 2026-12-22 - Two bullets")
        self.assertEqual(rows[3], "    L9 Decision (author): first choice.")
        self.assertEqual(rows[4], "    L11 Decision (author): second choice over two lines.")
        self.assertFalse(any("we decided" in r for r in rows))
        # an entry dated before the rule, without a decision line: first line naming the author
        self.assertTrue(rows[5].startswith("- L14 2026-12-20 - Before the rule :: Author:"))
        # older forms: a numbered "Decision." and a label that stands alone above its list
        self.assertEqual(rows[6], "- L17 2026-12-18 - Older forms")
        self.assertEqual(rows[7], "    L18 Decision: Proposition 3 states derivatives only.")
        self.assertEqual(rows[8], "    L20 Author decisions (2026-12-18): - drop the level claim. - keep the remark.")
        self.assertEqual(len(rows), 9)

    def test_decision_line_is_cut(self):
        lines = ["**Decision (author):** " + "word " * 100]
        (n, text), = dash.decision_lines(lines, 0, 1)
        self.assertEqual(n, 1)
        self.assertEqual(len(text), 320)
        self.assertTrue(text.endswith("..."))

    def test_prose_is_not_a_decision_line(self):
        lines = ["The decision of 2026-11-30 stands.", "decision: lower case at the line start",
                 "- **What the pilot decides.** Do the settings move the score?",
                 "Wording decided with a reviewer."]
        self.assertEqual(dash.decision_lines(lines, 0, len(lines)), [])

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

    def test_reading_list(self):
        todo = ("## Reading list\n\n### Method\n\n- [ ] **A and B (1999)** \u2014 [A <b>title</b>](https://doi.org/10.1/x%28y%29),\n"
                "      Journal. [Free](https://a.org/p). Why $\\eta$.\n- [x] **Read (2000)** \u2014 [T](https://b.org).\n\n"
                "## Tasks\n- [ ] **Real task** _(owner: Claude)_\n")
        brief = dash.brief_board(todo, dt.date(2027, 1, 1))
        self.assertIn("Open items: 1", brief)
        self.assertTrue(any("1 paper left" in l for l in brief))
        unread = [i for i in dash.parse_board(todo) if i["group"] == "reading" and not i["done"]]
        page = dash.reading_html(todo, unread)
        self.assertIn('<h3>Method</h3>', page)
        self.assertIn('href="https://doi.org/10.1/x%28y%29"', page)
        self.assertIn("A &lt;b&gt;title&lt;/b&gt;</a>", page)
        self.assertIn('href="https://a.org/p"', page)
        self.assertNotIn("javascript:", dash.linked("[x](javascript:alert(1))").replace("[x](javascript:", ""))
        new, what = dash.close_task(todo, "done", unread[0]["key"], "2027-01-01")
        self.assertEqual(what, "Read: A and B (1999)")
        self.assertEqual(sum(not i["done"] for i in dash.parse_board(new)), 1)


if __name__ == "__main__":
    unittest.main()
