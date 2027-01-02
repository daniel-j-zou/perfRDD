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
from experiments.scripts import page_test_budget as B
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

    def test_the_limit_on_dose_changes_is_kept_only_where_there_is_a_budget_curve(self):
        self.assertNotIn("band", self.check(band="0.2"))
        with mock.patch.dict(SETUP, budget="The average dose stays what it is today."):
            self.assertEqual(self.check(band="0.2")["band"], 0.2)
            self.assertNotIn("band", self.check(band=""))
            with self.assertRaises(ValueError):
                self.check(band="20")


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


class TestBudget(unittest.TestCase):
    """The best monotone curve at today's spending."""

    def problem(self, turn=1.0, levels=None, seed=0, n=6000, budget=None, **cfg):
        """Extra dose helps most at low eta (the effect of a unit of dose is 1 - 0.5 eta), so spending is best moved
        from high to low scores. ``turn`` = -1: today's dose falls with the score."""
        from experiments.methods import dose_schedule as ds
        rng = np.random.default_rng(seed)
        X, eta = rng.normal(size=(n, 2)), rng.normal(size=n)
        Q = X @ [0.8, -0.6] + eta
        A = np.clip(2 + 0.7 * turn * Q, 0, 4)
        if levels is not None:
            A = np.round(A)
        Y = eta + X[:, 0] + A * (1 - 0.5 * turn * eta) + rng.normal(size=n)
        basis = ds.DoseBasis(0.0, 4.0, levels=None if levels is None else np.asarray(levels, float))
        return SimpleNamespace(prob=ds.DoseProblem(Q, X, A, Y, X[:, :1], basis, a_lo=0.0), cluster=None, Y=Y, edges=np.quantile(Q, np.linspace(0, 1, 6)),
                               cfg={"levels": basis.levels, **cfg}, budget=budget or {})

    def test_a_dose_inside_a_gap_of_the_data_is_not_used(self):
        P = self.problem(n=12_000)
        prob = P.prob
        prob.A = np.where(prob.Q < 0, 0.0, np.clip(2 + prob.Q, 2, 4))         # nobody between 0 and 2, many just at 0
        prob.Y = prob.Y + 50 * (np.abs(prob.A) < 1e-9)                          # a fit that bends in the gap
        P.budget = {"kinks": (0.0,)}
        data = B.Data(P, {"model": "linear"})
        shape = B.shape_of(P, {}, data)
        for u in B.units_of(shape, data, data.fits(0), 0):
            allowed = u.ok[u.ok0].mean(0)
            self.assertEqual(allowed[(shape.lattice > 0.01) & (shape.lattice < 1.99)].max(), 0)
            self.assertGreater(min(allowed[0], allowed[np.abs(shape.lattice - 2.5).argmin()]), 0.5)

    def test_the_search_finds_what_a_mixture_of_two_curves_misses(self):
        """The gain is convex in the dose, so the best curves are steps, and an average of two steps is a poor curve."""
        P = self.problem(n=8000)
        data = B.Data(P, {"model": "linear"})
        shape = B.shape_of(P, {}, data)
        units = B.units_of(shape, data, data.fits(0), 0)
        for u in units:
            u.ok[:], u.ok0[:] = True, True
            table = np.maximum(shape.lattice - 2.5, 0) ** 2
            u.gain[:] = table[None] - np.interp(u.a0, shape.lattice, table)[:, None]
        h = B.best_lines(units)
        got, spend = (np.mean([u.under(h)[k].mean() for u in units]) for k in (1, 2))
        now = np.mean([u.spend0.mean() for u in units])
        self.assertLessEqual(abs(spend / now - 1), 2 * B.TOL)
        self.assertTrue((np.diff(h) >= -1e-9).all())
        every = [np.where(np.arange(len(h)) < k, low, 4.0) for k in range(1, len(h)) for low in np.linspace(0, 4, 81)]      # steps up to the top dose
        value = [np.mean([u.under(c)[1].mean() for u in units]) for c in every if np.mean([u.under(c)[2].mean() for u in units]) <= now]
        self.assertGreater(got, 0.97 * max(value))

    def test_an_unchanged_curve_changes_nothing(self):
        for link in ("linear", "logit"):
            P = self.problem()
            if link == "logit":
                P.prob.Y = (P.prob.Y > np.median(P.prob.Y)).astype(float)
            data = B.Data(P, {"model": link})
            shape = B.shape_of(P, {}, data)
            units = B.units_of(shape, data, data.fits(0), 0)
            value, groups = B.read(units, shape.today, P.edges)
            self.assertLess(np.abs(groups[2]).max() + abs(value["gain"]), 1e-12)
            self.assertEqual((value["raised"], value["lowered"]), (0, 0))
            self.assertAlmostEqual(value["spend"], value["spend_now"])

    def test_today_is_kept_exactly_when_nothing_is_better(self):
        P = self.problem()
        out = B.curve(P, {"model": "linear", "seed": 0, "band": 1e-12})      # no room to move
        self.assertEqual((out["gain"], out["raised"], out["lowered"]), (0.0, 0, 0))
        np.testing.assert_allclose(out["best"], out["today"], atol=1e-12)
        line = T.headline({"kind": "dose", "budget": out, "best": [{"dose": [1.0]}], "costs": [0.0], "r2": [{"r2": 0.5}]}, {"goal": "higher", "kind": "dose"})[0]
        self.assertEqual(line, "Best curve under today's budget: today's curve is kept.")

    def test_money_moves_to_where_it_helps_within_the_rules(self):
        for turn in (1.0, -1.0):
            P = self.problem(turn, n=36_000)               # enough for the narrow windows of the data rule
            with mock.patch.object(B, "halvings_for", lambda n: 2):
                out = B.curve(P, {"model": "linear", "seed": 0})
            eta = P.prob.Q - P.prob.X @ [0.8, -0.6]
            best, now = (np.interp(P.prob.Q, out["x"], out[key]) for key in ("best", "today"))
            truth = np.mean((best - now) * (1 - 0.5 * turn * eta))
            with self.subTest(turn):
                self.assertEqual(out["rising"], turn > 0)
                self.assertTrue((turn * np.diff(out["best"]) >= -1e-9).all() and (turn * np.diff(out["today"]) >= -1e-9).all())
                self.assertLess(abs(out["spend"] / out["spend_now"] - 1), 0.02)
                self.assertTrue(0.6 * truth < out["gain"] < 1.05 * truth)      # units outside the data count as unchanged
                self.assertGreater(truth, 0.2)                                 # of 0.31 for a flat curve, which leaves the data
                self.assertGreater(min(out["raised"], out["lowered"]), 0.1)
                first, last = (turn * (g["best"] - g["now"]) for g in (out["groups"][0], out["groups"][-1]))
                self.assertGreater(first if turn > 0 else -last, 0)      # the low-dose end gains, the high-dose end gives

    def test_a_limit_on_the_change_is_respected(self):
        out = B.curve(self.problem(), {"model": "linear", "seed": 0, "band": 0.1})
        now = np.array(out["today"])
        self.assertLessEqual(np.max(np.abs(np.array(out["best"]) - now) - 0.1 * now), 1e-6)

    def test_levels_are_kept_and_the_choice_is_the_best_one(self):
        P = self.problem(levels=(1, 2, 3, 4), budget={"groups": np.linspace(-5, 5, 9)})
        data = B.Data(P, {"model": "linear"})
        shape = B.shape_of(P, {}, data)
        units = B.units_of(shape, data, data.fits(0), 0)
        h = B.best_steps(units)
        self.assertTrue(np.isin(h, shape.steps).all() and (np.diff(h) >= 0).all())
        gain = lambda c: np.mean([u.under(c)[1].mean() for u in units])
        cost = lambda c: np.mean([u.under(c)[2].mean() for u in units])
        self.assertLessEqual(abs(cost(h) - cost(shape.today)), B.NEAR_BUDGET * cost(shape.today) + 1e-9)
        self.assertGreaterEqual(gain(h), gain(shape.today))

    def test_ties_do_not_decide_the_direction(self):
        q, A = np.arange(1000.0), np.where(np.arange(1000) < 100, 1.0, 0.0)
        P = self.problem()
        self.assertEqual(B.Shape(q, A, P.prob).sign, -1.0)
        self.assertEqual(B.Shape(q, A[::-1], P.prob).sign, 1.0)

    def test_the_closest_ordered_curve(self):
        from sklearn.isotonic import IsotonicRegression
        rng = np.random.default_rng(0)
        for sign in (1.0, -1.0):
            for _ in range(50):
                y, w = np.round(rng.normal(size=13), 1), rng.exponential(size=13)       # rounding gives ties
                np.testing.assert_allclose(B.in_order(y, w, sign), IsotonicRegression(increasing=sign > 0).fit_transform(np.arange(13), y, sample_weight=w), atol=1e-12)

    def test_the_pieces_run_on_the_cluster_are_the_pages_own(self):
        from experiments.scripts import page_test_spread as S
        P, req = self.problem(n=3000), {"model": "linear", "seed": 4}
        page = B.curve(P, req)["each"]
        mine = [S.one(P, req, "halving", k) for k in range(len(page))]
        np.testing.assert_allclose([m["gain"] for m in mine], page, rtol=1e-12)
        P.cluster = np.random.default_rng(1).integers(0, 700, 3000)
        P.cluster = np.unique(P.cluster, return_inverse=True)[1]
        rows = np.split(np.argsort(P.cluster, kind="stable"), np.cumsum(np.bincount(P.cluster))[:-1])
        idx = np.concatenate([rows[k] for k in np.random.default_rng(1_009).integers(0, len(rows), len(rows))])
        np.testing.assert_array_equal(S.resample(P.cluster, 3000, 1_009), idx)
        self.assertAlmostEqual(S.one(P, req, "draw", 5)["gain"], B.draw(P, req, idx, 1_009), places=12)
        s = S.summarize({"halving": mine, "draw": mine[:4]}, sign=-1)
        self.assertAlmostEqual(s["change"], -np.mean(page))
        self.assertEqual((s["halvings"], s["draws"], len(s["groups"])), (len(page), 4, 5))

    def test_repeated_units_stay_in_one_half(self):
        ids = np.array([5, 3, 5, 8, 3, 5])
        side = B.halves(ids, 0)
        self.assertEqual(len({(i, s) for i, s in zip(ids, side)}), 3)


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
                    self.assertEqual(x["kind"] == "dose", bool(x.get("budget") or x.get("no_budget")))


if __name__ == "__main__":
    unittest.main()
