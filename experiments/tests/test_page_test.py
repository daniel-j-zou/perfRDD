"""Tests run from the data page: the request checks, the history, and the estimates at every cost."""
import importlib.util
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from experiments.scripts import page_test as T
from experiments.scripts import page_test_setups as S

TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "data_tests.py"
spec = importlib.util.spec_from_file_location("data_tests", TOOL)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)

SETUP = {"key": "main", "kind": "one", "covariates": [{"name": "age"}, {"name": "sex"}, {"name": "group", "only_effect": True}],
         "varies": ["age"], "ranges": [{"label": "the score", "now": 0.0, "lo": -2.0, "hi": 2.0, "min": -5.0, "max": 5.0}],
         "models": ["logit", "linear"], "goal": "higher", "trim": 0.1, "seed": 1}


class TestRequests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(page, "records", lambda name: {"a": {"setups": [SETUP]}})
        patch.start()
        self.addCleanup(patch.stop)

    def check(self, **more):
        return page.check_request({"source": "a", "setup": "main", **more})[0]

    def test_defaults_come_from_the_setup(self):
        out = self.check()
        self.assertEqual((out["covariates"], out["varies"], out["range"], out["model"], out["goal"]),
                         (["age", "sex", "group"], ["age"], [[-2.0, 2.0]], "logit", "higher"))

    def test_a_group_used_only_for_the_effect_is_always_kept(self):
        self.assertEqual(self.check(covariates=["sex"], varies=[])["covariates"], ["sex", "group"])

    def test_what_the_page_cannot_send_is_refused(self):
        for bad in ({"source": "b"}, {"setup": "other"}, {"covariates": ["zzz"]}, {"covariates": ["group"]}, {"varies": ["sex"], "covariates": ["age"]},
                    {"trim": 0.9}, {"trim": "x"}, {"draws": 5}, {"seed": -1}, {"cost_lo": 2, "cost_hi": 1}, {"range": [[1, -1]]}, {"range": [[-9, 1]]},
                    {"range": [["nan", 1]]}, {"range": [[0, 1], [0, 1]]}, {"model": "forest"}, {"goal": "sideways"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.check(**bad)


class TestFiles(unittest.TestCase):
    def test_only_results_notes_and_scripts_open(self):
        self.assertTrue(page.servable("code/experiments/datasets/fl_grades_2002/README.md")["file"].endswith("README.md"))
        for name in ("code/RESEARCH_LOG.md", "code/tools/dashboard.py", "code/experiments/datasets/gpa/data/x.csv", "../../../etc/hosts",
                     "code/experiments/runs/../../.git/config"):
            with self.subTest(name), self.assertRaises((ValueError, OSError)):
                page.servable(name)

    def test_a_run_name_cannot_leave_its_folder(self):
        for name in ("../../x", "a/../../b", "a", ""):
            with self.subTest(name), self.assertRaises((ValueError, OSError)):
                page.file_of(name)


class TestHistory(unittest.TestCase):
    def test_history_shows_decisions_results_and_saved_tests(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(page, "TESTS", pathlib.Path(folder)):
            base = len(page.history("fl_grades_2002")["items"])
            saved = pathlib.Path(folder) / "fl_grades_2002"
            saved.mkdir()
            (saved / "20270101-120000-abcd.json").write_text(json.dumps({
                "state": "failed", "started": "2027-01-01T12:00:00", "title": "A test", "run": "fl_grades_2002/20270101-120000-abcd", "request": {"source": "fl_grades_2002"}, "error": "no units"}))
            items = page.history("fl_grades_2002")["items"]
        self.assertEqual(len(items), base + 1)
        self.assertLessEqual({"decision", "result", "log", "script", "test"}, {i["kind"] for i in items})
        self.assertEqual(next(i for i in items if i["kind"] == "test")["text"], ["no units"])
        dates = [i["date"] for i in items if i["date"]]
        self.assertEqual(dates, sorted(dates, reverse=True))

    def test_excerpts_are_plain_text(self):
        self.assertEqual(page.snippets("**Kept.** `gpa` stays", page.re.compile("gpa")), ["Kept. gpa stays"])


def one_score_problem(n=6000, seed=0, goal="higher", model="linear"):
    """Score X + eta, treated at or above 0; the effect equals the score, so the best threshold at cost c is c."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 2))
    q = X @ [1.0, 0.5] + rng.standard_normal(n)
    sign = 1.0 if goal == "higher" else -1.0
    Y = sign * (q * (q >= 0) + X[:, 0]) + 0.5 * rng.standard_normal(n)
    names = ["a", "b"]
    row = S.one("main", "Main", lambda: (q, X, names, Y, 0.0, {}), "Score", "outcome", goal, "above", (-1.5, 1.5), names)
    setup = {**SETUP, "covariates": [{"name": c, "columns": [c]} for c in names], "scores": ["Score"], "side": "above", "goal": goal}
    req = {"covariates": names, "varies": names, "range": [[-1.5, 1.5]], "trim": 0.05, "seed": 1, "goal": goal, "model": model, "draws": 0,
           "cost_lo": -0.8, "cost_hi": 0.8}
    return S.build_one(row, setup, req), req


class TestEstimates(unittest.TestCase):
    def test_best_threshold_follows_the_cost(self):
        for goal in ("higher", "lower"):
            P, req = one_score_problem(goal=goal)
            out = T.one_score(P, req, lambda step: None)
            best = np.array([b["theta"][0] for b in out["rules"][0]["best"]])
            np.testing.assert_allclose(best, out["costs"], atol=0.2)
            self.assertEqual(sum(b["ends"] for b in out["rules"][0]["best"]), 0)

    def test_one_fit_gives_the_value_at_any_cost(self):
        from experiments.scripts import binary_outcome_routes as R
        from experiments.scripts import taxi_four_role as M
        P, req = one_score_problem(n=3000)
        grid, fits = T.one_score_fits(P, req, 1, keep_effect=False)
        blocks = np.array_split(np.random.default_rng(1).permutation(len(P.Y)), 4)
        P.design.cost = 0.4
        refit = R.rotation(P.data, P.design, {role: blocks[j] for j, role in enumerate(M.ROLES)}, "lpm")
        np.testing.assert_allclose((fits[0]["u0"] - 0.4 * fits[0]["mass"])[::50], [refit.value(p) for p in grid[::50]], atol=1e-10)

    def test_jump_at_a_threshold(self):
        rng = np.random.default_rng(3)
        x = rng.uniform(-1, 1, 20000)
        b, se = T.jumps(x, (2 * (x >= 0) + x + 0.3 * rng.standard_normal(len(x)))[:, None], 0.5)[:2]
        self.assertAlmostEqual(float(np.ravel(b)[0]), 2, delta=4 * float(np.ravel(se)[0]))

    def test_sets_of_indicators_count_as_one_covariate(self):
        rng = np.random.default_rng(0)
        kind = rng.integers(0, 5, 400)
        names = ["age"] + [f"state_{k}" for k in "abcde"] + ["income", "income_missing"]
        X = np.column_stack([rng.normal(size=400)] + [kind == k for k in range(5)] + [rng.normal(size=400), rng.random(400) < 0.1]).astype(float)
        self.assertEqual([(g["name"], len(g["columns"])) for g in T.grouped(names, X)], [("age", 1), ("state", 5), ("income", 2)])


class TestDoses(unittest.TestCase):
    """The page's own dose loop against the estimator's functions."""

    @classmethod
    def setUpClass(cls):
        from experiments.methods import dose_schedule as ds
        rng = np.random.default_rng(3)
        n = 6000
        X = rng.normal(size=(n, 3))
        eta = rng.normal(size=n)
        Q = X @ [0.6, -0.4, 0.2] + eta
        A = np.clip(1.5 + 0.8 * Q + 0.5 * X[:, 0], 0, 4)
        p = 1 / (1 + np.exp(1.2 - 0.4 * A - 0.3 * eta))
        cls.prob = ds.DoseProblem(Q, X, A, (rng.random(n) < p).astype(float), X[:, :1], ds.DoseBasis(0.0, 4.0), a_lo=0.0)
        cls.doses, cls.edges = np.linspace(0, 4, 9), np.quantile(Q, np.linspace(0, 1, 6))

    def problem(self, **cfg):
        return SimpleNamespace(prob=self.prob, cluster=None, cfg={"n_bins": None, **cfg}, doses=self.doses, edges=self.edges)

    def test_the_loop_repeats_the_estimator(self):
        usual = T.dose_fit(self.problem(), {"model": "linear"}, 0)["psi"]
        everyone = T.dose_fit(self.problem(region=np.ones(len(self.prob.Y), bool)), {"model": "linear"}, 0)["psi"]
        np.testing.assert_allclose(everyone, usual, atol=1e-10)

    def test_a_logit_effect_is_a_change_in_the_probability(self):
        from experiments.methods import dose_schedule as ds
        got = T.dose_fit(self.problem(), {"model": "logit"}, 0)["psi_rot"][0]
        fold, (r0, r1, r2) = ds.make_folds(len(self.prob.Y), 0, None), ds.ROTATIONS[0]
        n_fit = (self.prob.in_range & (fold == 1)).sum()
        eta = ds.first_stage(self.prob.Q, self.prob.X, fold == r0)[1]
        fit = ds.outcome_fit(self.prob, eta, fold == r1, max(3, int(round(n_fit ** 0.2))), max(3, int(round(n_fit ** (1 / 7)))), link="logit")
        ev = fold == r2
        where = np.clip(np.searchsorted(self.edges, self.prob.Q[ev], side="right") - 1, 0, 4)
        for j, a in enumerate(self.doses):
            change = ds.effect(fit, eta[ev], self.prob.X[ev], self.prob.Z[ev], np.full(ev.sum(), a), np.zeros(ev.sum()), 0.0)[0]
            np.testing.assert_allclose(got[:, j], [change[where == b].mean() for b in range(5)], atol=1e-10)
        self.assertLess(np.abs(got).max(), 1)


class TestSetups(unittest.TestCase):
    def test_a_source_has_tests_or_a_reason(self):
        self.assertFalse(set(S.ALL) & set(S.NOT_CONNECTED))
        described = json.loads(T.SETUPS.read_text())
        self.assertEqual(set(described), set(S.ALL) | set(S.NOT_CONNECTED))

    def test_names_that_depend_on_the_source(self):
        self.assertEqual(S.plain_name("ed"), "Low-income pupils")
        self.assertEqual(S.plain_name("ed", "ccb"), "Main earner's education")

    def test_the_effect_changes_only_with_the_recorded_columns(self):
        groups = [{"name": "chain", "columns": ["chain_a", "chain_b", "chain_c"]}, {"name": "age", "columns": ["age"]}, {"name": "sex", "columns": ["sex"]}]
        self.assertEqual(S.with_effect_columns(groups, ["chain_a", "chain_b", "age"]), ["chain", "age"])
        names = ["age", "chain_a", "chain_b", "chain_c", "sex"]
        self.assertEqual(T.columns(names, groups, ["chain", "age"], effect=True), [0, 1, 2])
        self.assertEqual(T.columns(names, groups, ["chain", "age"]), [0, 1, 2, 3])

    def test_an_unstable_fit_does_not_stretch_the_costs(self):
        self.assertLessEqual(max(T.cost_grid([-1.0, 5e5], limit=2.0)), 4.0)
        self.assertIn(0.0, T.cost_grid([-1.0, 5e5], limit=2.0))

    def test_every_described_test_exists_and_has_what_the_page_needs(self):
        described = json.loads(T.SETUPS.read_text())
        sources = {r["id"] for r in json.loads((T.SETUPS.parent / "sources.json").read_text())}
        self.assertLessEqual(set(described), sources)
        for source, row in described.items():
            if source in S.NOT_CONNECTED:
                self.assertEqual(row, {"setups": [], "why_not": S.NOT_CONNECTED[source]})
                continue
            self.assertEqual([x["key"] for x in row["setups"]], [x["key"] for x in S.ALL[source]])
            for x in row["setups"]:
                with self.subTest(source=source, key=x["key"]):
                    self.assertTrue(x["label"] and x["outcome"] and x["covariates"] and x["models"])
                    self.assertTrue(all(c["label"] for c in x["covariates"]))
                    self.assertTrue(all(r["min"] <= r["lo"] < r["hi"] <= r["max"] for r in x["ranges"]))


if __name__ == "__main__":
    unittest.main()
