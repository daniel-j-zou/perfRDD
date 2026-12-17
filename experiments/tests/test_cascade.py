"""Tests of the model-cascade pilot scripts, on made-up problems and a stand-in for vLLM."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import cascade_generate as cgen  # noqa: E402
import cascade_grade as cg  # noqa: E402
import cascade_screen as cs  # noqa: E402
import cascade_units as cu  # noqa: E402


def make_data(tmp_path):
    (tmp_path / "gsm8k").mkdir(); (tmp_path / "mmlu_pro").mkdir()
    rec = lambda k: dict(question=f"Ann has {k} pens and buys {k} more. How many?",
                         answer=f"She has {k}+{k} = <<{k}+{k}={2 * k}>>{2 * k} pens.\n#### {2 * k:,}")
    for split, ks in (("test", range(1, 301)), ("train", range(1000, 1050))):
        pd.DataFrame([rec(k) for k in ks]).to_parquet(tmp_path / "gsm8k" / f"{split}-00000-of-00001.parquet")
    q = lambda i, c, split: dict(question_id=i, question=f"{split} item {i}?", options=["no", "yes", "maybe"], answer="B", answer_index=1,
                          category=c, cot_content="A: Let's think step by step. It is yes. The answer is (B).")
    for split, n in (("test", 150), ("validation", 5)):
        df = pd.DataFrame([q(1000 * k + i, c, split) for k, c in enumerate(("law", "physics")) for i in range(n)])
        df.to_parquet(tmp_path / "mmlu_pro" / f"{split}-00000-of-00001.parquet")
    with open(tmp_path / "passages.jsonl", "w") as f:
        for k in range(60):
            f.write(json.dumps(dict(passages=[dict(docid=str(k), text=" ".join(f"w{k}_{j}" for j in range(100)))])) + "\n")
    cu.main(["--data", str(tmp_path), "--context", str(tmp_path / "passages.jsonl"), "--outdir", str(tmp_path / "out")])
    return tmp_path / "out"


def approx(x):
    """Equality up to rounding error, for use with ==."""
    class A:
        def __eq__(self, y):
            return abs(x - y) < 1e-9 * max(1.0, abs(x))
    return A()


def load(d):
    return cu.read_jsonl(d / "units_pilot.jsonl"), cu.read_json(d / "inputs_pilot.json")


GRADING = [
    ("so 18.\nAnswer: 18", "gsm8k", "18", 1, "line"),
    ("**Answer:** $1,234.00", "gsm8k", "1234", 1, "line"),
    ("**Answer**: 12 apples", "gsm8k", "12", 1, "line"),
    ("Answer: 3 * 6 = 18", "gsm8k", "18", 1, "line"),
    ("Answer: \\boxed{-5}", "gsm8k", "-5", 1, "line"),
    ("Answer: 1/2", "gsm8k", "0.5", 1, "line"),
    ("Answer: 7\nWait, that is wrong.\nAnswer: 8", "gsm8k", "8", 1, "line"),
    ("Thus \\boxed{\\text{42}}.", "gsm8k", "42", 1, "boxed"),
    ("The final answer is 42.", "gsm8k", "42", 1, "phrase"),
    ("She has 5 and then 9.", "gsm8k", "9", 1, "last number"),
    ("Answer: 17", "gsm8k", "18", 0, "line"),
    ("Answer: B", "mmlu_pro", "B", 1, "line"),
    ("Answer: (C) because", "mmlu_pro", "C", 1, "line"),
    ("**Answer: D. yes**", "mmlu_pro", "D", 1, "line"),
    ("Answer: $\\boxed{E}$", "mmlu_pro", "E", 1, "line"),
    ("The correct answer is F.", "mmlu_pro", "F", 1, "phrase"),
    ("Answer: Because it is so", "mmlu_pro", "B", 0, "none"),
    ("I do not know", "mmlu_pro", "A", 0, "none"),
]


class FakeLLM:
    calls = 0

    def __init__(self, **kw):
        self.kw = kw

    def get_tokenizer(self):
        return types.SimpleNamespace(all_special_ids=[0], apply_chat_template=lambda m, **k: "\n".join(x["content"] for x in m))

    def generate(self, prompts, params):
        FakeLLM.calls += len(prompts)
        outs = []
        for _ in prompts:
            toks = [(5, "It is fine.\n", -0.1), (6, "Answer", -0.2), (7, ":", -0.3), (8, " 8", -0.4), (0, "", -0.05)]
            lps = [{t: types.SimpleNamespace(logprob=lp, decoded_token=s)} for t, s, lp in toks]
            c = types.SimpleNamespace(token_ids=[t for t, _, _ in toks], logprobs=lps, text="It is fine.\nAnswer: 8", finish_reason="stop")
            outs.append(types.SimpleNamespace(outputs=[c], prompt_token_ids=[1] * 10))
        return outs


class CascadeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with contextlib.redirect_stderr(io.StringIO()):
            cls.data = make_data(pathlib.Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_units_and_prompts(self):
        units, inputs = load(self.data)
        assert len(units) == 4000 and len({u["unit_id"] for u in units}) == 4000
        assert len(inputs["problems"]) == 500
        assert {u["set"] for u in units[:64]} == set(cu.SETS)
        examples = {e["question"] for s in inputs["examples"].values() for v in s.values() for e in v}
        assert not examples & {p["question"] for p in inputs["problems"].values()}
        for u in units[:300]:
            assert len(cu.context_text(u, inputs["context"]).split()) == u["context_words"]
            system, user = cu.messages(u, inputs)
            assert system["content"].count("Question:") == u["n_examples"]
            assert user["content"].endswith(inputs["problems"][u["pid"]]["question"])
        text = json.dumps(inputs["examples"])
        assert "<<" not in text and "The answer is" not in text
        temp = np.array([u["temperature"] for u in units]); words = np.array([u["context_words"] for u in units])
        assert abs(temp.mean() - 0.5) < 0.02 and abs(words.mean() - 750) < 30 and abs(np.corrcoef(temp, words)[0, 1]) < 0.05

    def test_no_context_keeps_the_other_settings(self):
        tmp = self.data.parent
        with contextlib.redirect_stderr(io.StringIO()):
            cu.main(["--data", str(tmp), "--no-context", "--sets", "gsm8k", "--outdir", str(tmp / "plain")])
        units, inputs = load(tmp / "plain")
        assert len(units) == 2000 and not inputs["context"]
        before = {u["unit_id"]: u for u in load(self.data)[0]}
        for u in units:
            old = before[u["unit_id"]]
            assert all(u[k] == old[k] for k in ("temperature", "n_examples", "template", "seed")) and u["context_words"] == 0
        assert cu.messages(units[0], inputs)[1]["content"].startswith("Question:")
        rows = [dict(r, context_words=0) for r in cs.fake_rows(800)]
        assert "context (per" not in cs.report(rows, "x", 0.05)

    def test_grading(self):
        for text, kind, gold, ok, how in GRADING:
            with self.subTest(text=text):
                self.assertEqual(cg.grade(text, gold, kind), (ok, how))

    def test_answer_below_a_heading(self):
        for text, want in [("x = 1\n\n### Final Answer:\n\nAnswer: E", "E"), ("### **Answer:**\nAnswer: C", "C"),
                           ("### Final Answer:\n**Answer: G**", "G"), ("### Final Answer:\n\n**J**", "J"),
                           ("Answer: B would be wrong.\n\n### Final Answer:\n(D) 4 m", "D"),
                           ("### Final Answer:\nAnswer: F. 16.6 in.", "F"), ("E. Outer core", "E"), ("G", "G"),
                           ("Answer: None of the given options.", None), ("A long answer without a choice", None)]:
            self.assertEqual(cg.extract(text, "mmlu_pro")[0], want, text)
        self.assertEqual(cg.extract("### Final Answer:\n\nAnswer: 1,250", "gsm8k")[0], 1250)

    def test_cut_answer_is_not_read_from_a_bare_number(self):
        self.assertEqual(cg.grade("First, 5 + 4 = 9", "9", "gsm8k", finish="length"), (0, "none"))

    def test_generate_resume_grade_and_report(self):
        data = self.data
        stand_ins = dict(vllm=types.SimpleNamespace(LLM=FakeLLM, SamplingParams=lambda **k: k, __version__="x"),
                         torch=types.SimpleNamespace(__version__="x", cuda=types.SimpleNamespace(get_device_name=lambda i: "fake")))
        patch = mock.patch.dict(sys.modules, stand_ins)
        patch.start(); self.addCleanup(patch.stop)
        base = ["--inputs", str(data / "inputs_pilot.json"), "--units", str(data / "units_pilot.jsonl"), "--model", "m", "--chunk", "50"]
        small, large = data / "answers_s.jsonl", data / "answers_l.jsonl"
        cgen.main(base + ["--out", str(small), "--limit", "120", "--keep-logprobs"])
        with open(small, "a") as f:
            f.write('{"unit_id": "half')                        # a run stopped while writing
        before = FakeLLM.calls
        cgen.main(base + ["--out", str(small), "--limit", "200", "--keep-logprobs"])
        assert FakeLLM.calls - before == 80
        recs = cu.read_jsonl(small)
        units, _ = load(data)
        assert [r["unit_id"] for r in recs] == [u["unit_id"] for u in units[:200]]
        assert recs[0]["q_all"] == approx(1.05 / 5) and recs[0]["q_text"] == approx(0.25)
        assert recs[0]["q_final"] == approx(0.2 + 0.3 + 0.4 + 0.05)
        cgen.main(base + ["--out", str(large), "--limit", "200"])
        assert "logprobs" not in cu.read_jsonl(large)[0]
        with contextlib.redirect_stderr(io.StringIO()):
            for k in range(3):
                cgen.main(base + ["--out", str(data / f"answers_p_s{k}.jsonl"), "--limit", "200", "--shard", f"{k}/3"])
        assert cg.read_answers(str(data / "answers_p.jsonl")) == cg.read_answers(str(large))
        cg.main(["--dir", str(data), "--small", "s", "--large", "l"])
        rows = cu.read_jsonl(data / "rows_s_l.jsonl")
        assert len(rows) == 200
        right = [r for r in rows if r["pid"] == "gsm8k_test_3"]
        assert all(r["Y0"] == r["Y1"] == 1 for r in right) and all(r["Y0"] == 0 for r in rows if r["set"] == "mmlu_pro")

    def test_best_threshold_and_band_by_enumeration(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            q = rng.integers(0, 12, 30).astype(float); w = rng.choice([-1.05, -0.05, 0.95], 30)
            cuts = [-np.inf] + sorted(set(q))
            a, tot = cs.best_threshold(q, w)
            assert tot == approx(max(w[q > c].sum() for c in cuts)) and w[q > a].sum() == approx(tot)
            lo, hi, tb = cs.best_band(q, w)
            assert tb == approx(max([0.0] + [w[(q > c) & (q <= d)].sum() for c in cuts for d in cuts if d > c]))
            assert w[(q > lo) & (q <= hi)].sum() == approx(tb)

    def test_band_check_tells_the_two_shapes_apart(self):
        def gap(band):
            rows = cs.fake_rows(8000, band)
            g = np.unique([r["pid"] for r in rows], return_inverse=True)[1]
            r = cs.band_against_threshold(np.array([x["Q"] for x in rows]), np.array([x["Y1"] - x["Y0"] - 0.05 for x in rows]), g, 40)
            return (r[:, 1] - r[:, 0]).mean()
        assert gap(False) < 0.002 < gap(True)

    def test_replay_wrapper_runs_the_online_rules(self):
        import subprocess
        rows = cs.fake_rows(2000)
        for r in rows:
            r["context_words"] = 0                     # as in the pool: a constant setting is dropped
        path = os.path.join(self.tmp.name, "replay_rows.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        script = os.path.join(os.path.dirname(cs.__file__), "cascade_replay.py")
        run = lambda *a: subprocess.run([sys.executable, script, *a], capture_output=True, text=True, check=True).stdout
        out = run("eg", path, "--sizes", "500", "--reps", "2")
        assert "5 covariates" in out and "N=   500: EG regret" in out
        out = run("sieve", path, "--rules", "quad", "dr-sgd", "--sizes", "500", "--reps", "2", "--shift", "0.05")
        assert "score log(Q + 0.05)" in out and "rule=dr-sgd N=500" in out


if __name__ == "__main__":
    unittest.main()
