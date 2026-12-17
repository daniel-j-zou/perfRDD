"""Grade the cascade answers and join both outcomes (manuscript online_settings.tex, 4.2).

Reads the units, the problems and one answers file per model (cascade_generate.py) and writes one
row per unit: the settings, the score Q of the small model, Y0 (small model correct), Y1 (large
model correct) and the token counts. No GPU; rerun it whenever the grading changes.

An answer is read from the last line "Answer: ..." (or the line after a heading "Answer:"), then from \\boxed{...}, then from "the answer is ...". An answer that stopped by itself may also end
in a bare number (GSM8K) or be nothing but the chosen option (MMLU-Pro). The way each
answer was read is stored (how0, how1), and an answer that cannot be read counts as wrong.

Usage:
  python cascade_grade.py --dir experiments/runs/cascade_pilot --stage pilot --small 4b --large 32b
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_units as cu  # noqa: E402

NUM = r"[-+]?\$?\s?\d[\d,]*(?:\.\d+)?|[-+]?\$?\s?\.\d+"


def _clean(s):
    s = re.sub(r"\\(?:text|mathrm|mathbf|boxed)\s*\{([^{}]*)\}", r"\1", s)
    return s.replace("**", "").replace("\\$", "").replace("$", "").replace("\\,", "").replace("\\(", "(").replace("\\)", ")").strip()


def to_number(s):
    """The number stated in a short string: after '=' if there is one, else the first one."""
    s = _clean(s)
    m = re.search(r"\\d?frac\{(-?\d+)\}\{(\d+)\}", s)
    if m and int(m.group(2)):
        return int(m.group(1)) / int(m.group(2))
    if "=" in s:
        s = s.rsplit("=", 1)[1]
    m = re.search(r"([-+]?\d[\d,]*)\s*/\s*(\d[\d,]*)", s)
    if m and float(m.group(2).replace(",", "")):
        return float(m.group(1).replace(",", "")) / float(m.group(2).replace(",", ""))
    m = re.search(NUM, s)
    return float(re.sub(r"[,$\s]", "", m.group(0))) if m else None


def to_letter(s):
    m = re.match(r"[\s(\[{]*([A-J])(?![A-Za-z])", _clean(s))
    return m.group(1) if m else None


def extract(text, kind, finish="stop"):
    """(answer, how): a float for gsm8k, a letter for mmlu_pro, None if nothing can be read."""
    read = to_number if kind == "gsm8k" else to_letter
    # The answer must be on the line of the colon: "### Final Answer:\n\nAnswer: E" is one heading and one answer.
    head = r"[Aa]nswer[ \t]*(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?"
    found = [(m.start(), "line", m.group(1)) for m in re.finditer(head + r"[ \t]*([^\n]+)", text)]
    found += [(m.start(), "next line", m.group(1)) for m in re.finditer(head + r"[ \t]*\n\s*([^\n]+)", text)]
    spans = [(how, s) for _, how, s in sorted(found)]
    boxed = [("boxed", m.group(1)) for m in re.finditer(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)]
    phrase = [("phrase", m.group(1)) for m in re.finditer(r"[Aa]nswer is:?\s*([^\n]+)", text)]
    for group in (spans, boxed, phrase):
        for how, s in reversed(group):
            v = read(s)
            if v is not None:
                return v, how
    if kind == "gsm8k" and finish == "stop":
        nums = re.findall(NUM, _clean(text))
        if nums:
            return float(re.sub(r"[,$\s]", "", nums[-1])), "last number"
    if kind == "mmlu_pro" and finish == "stop":
        m = re.fullmatch(r"\(?([A-J])(?:[).:][^\n]*)?", _clean(text))
        if m:
            return m.group(1), "option only"
    return None, "none"


def grade(text, gold, kind, finish="stop"):
    v, how = extract(text, kind, finish)
    if v is None:
        return 0, how
    if kind == "gsm8k":
        return int(abs(v - float(gold)) < 1e-6 * max(1.0, abs(float(gold)))), how
    return int(v == gold), how


def join(units, problems, small, large):
    rows = []
    for u in units:
        a0, a1 = small.get(u["unit_id"]), large.get(u["unit_id"])
        if a0 is None or a1 is None:
            continue
        gold = problems[u["pid"]]["gold"]
        y0, how0 = grade(a0["answer"], gold, u["set"], a0["finish"])
        y1, how1 = grade(a1["answer"], gold, u["set"], a1["finish"])
        row = {k: v for k, v in u.items() if k != "context_ids"}
        row.update(Q=a0["q_all"], Q_text=a0["q_text"], Q_final=a0.get("q_final"), Q_large=a1["q_all"],
                   Y0=y0, Y1=y1, how0=how0, how1=how1, finish0=a0["finish"], finish1=a1["finish"],
                   n_gen0=a0["n_gen"], n_gen1=a1["n_gen"], n_prompt=a0["n_prompt"])
        if a0.get("logprobs"):
            s = [-x for x in a0["logprobs"]]
            row.update(Q_max=max(s), Q_sum=sum(s), Q_first20=sum(s[:20]) / len(s[:20]))
        rows.append(row)
    return rows


def read_answers(path):
    """Answers of one model by unit: one file, or the shards answers_<tag>_s<k>.jsonl of an array job."""
    stem = path[:-len(".jsonl")]
    files = [path] if os.path.exists(path) else sorted(glob.glob(glob.escape(stem) + "_s[0-9]*.jsonl"))
    if not files:
        raise FileNotFoundError(path)
    return {r["unit_id"]: r for p in files for r in cu.read_jsonl(p)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--small", required=True, help="tag of the small model's answers file")
    ap.add_argument("--large", required=True, help="tag of the large model's answers file")
    a = ap.parse_args(argv)
    p = lambda name: os.path.join(a.dir, name)
    units = cu.read_jsonl(p(f"units_{a.stage}.jsonl"))
    rows = join(units, cu.read_json(p(f"inputs_{a.stage}.json"))["problems"],
                read_answers(p(f"answers_{a.small}.jsonl")), read_answers(p(f"answers_{a.large}.jsonl")))
    with open(p(f"rows_{a.small}_{a.large}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} of {len(units)} units have both answers")
    for which in ("how0", "how1"):
        print(which, {h: sum(r[which] == h for r in rows) for h in sorted({r[which] for r in rows})})


if __name__ == "__main__":
    main()
