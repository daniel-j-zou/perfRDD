"""Units of the adaptive-retrieval setting (manuscript online_settings.tex, Section 4.1).

A unit is a PopQA question asked with randomized prompt settings. This module splits PopQA into
a worked-example bank, a chat-history bank and evaluation questions, draws the settings of each
unit, and builds the chat messages of the closed-book prompt (D = 0) and the retrieval prompt
(D = 1). It needs no GPU and no tokenizer; popqa_generate.py renders the messages with the
model's chat template.

Covariates screened in the pilot (author, 2026-12-06: "Yes, test them"):
  template     one of four system prompts (prompt versions an operator A/B-tests)
  n_examples   0-4 worked examples in the system prompt: the first n of a fixed list of four
  n_history    0-40 earlier chat turns, each another PopQA question with the model's own
               closed-book answer (filled in by popqa_generate.py); the continuous covariate
               is the number of tokens these turns take
  typo_rate    uniform on [0, 0.08]: the chance that each letter of the question is mistyped;
               the retrieval query is the mistyped question, as a user would send it
  temperature  uniform on [0, 1], used for both answers of the unit
  log_pop      log10(1 + monthly page views of the subject entity): not randomized, tested only
The order of a prompt is [system + examples][history][passages][question], so the two prompts
of a unit share everything before the last user message.

Usage:
  python popqa_units.py --popqa test.tsv --stage pilot --out units_pilot.jsonl
"""
import argparse
import ast
import csv
import json
import math
import sys

import numpy as np

SPLIT_SEED = 20261206
N_EXAMPLE_BANK = 4
N_HISTORY_BANK = 1000
STAGES = {"pilot": (0, 500, 8), "pool": (500, 5500, 4)}  # eval slice [a, b), draws per question
MAX_HISTORY = 40
MAX_TYPO = 0.08

TEMPLATES = [
    "You are a helpful assistant. Answer the user's question with a short phrase, without "
    "explanation.",
    "Answer the following factual question. Reply with only the answer, as briefly as possible.",
    "You are a knowledgeable encyclopedia assistant. Give the shortest correct answer to each "
    "question. Do not explain.",
    "Respond with just the answer to the user's question: a name, a place or a short phrase.",
]
PASSAGE_HEADER = "Retrieved passages (they may or may not be relevant):"

QWERTY_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def _neighbors():
    pos = {ch: (r, c) for r, row in enumerate(QWERTY_ROWS) for c, ch in enumerate(row)}
    nb = {}
    for ch, (r, c) in pos.items():
        nb[ch] = [o for o, (r2, c2) in pos.items() if o != ch and abs(r2 - r) <= 1 and abs(c2 - c) <= 1]
    return nb


NEIGHBORS = _neighbors()


def read_popqa(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            try:
                answers = json.loads(r["possible_answers"])
            except json.JSONDecodeError:
                answers = ast.literal_eval(r["possible_answers"])
            rows.append(dict(row=i, id=str(r["id"]), question=r["question"], prop=r["prop"],
                             subj=r["subj"], obj=r["obj"], s_pop=int(float(r["s_pop"])),
                             o_pop=int(float(r["o_pop"])), answers=[str(a) for a in answers]))
    return rows


def split(rows):
    """Seeded split into the example bank, the history bank and the evaluation questions."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(rows))
    examples, seen_props = [], set()
    for j in perm:
        if rows[j]["prop"] not in seen_props:
            examples.append(int(j)); seen_props.add(rows[j]["prop"])
        if len(examples) == N_EXAMPLE_BANK:
            break
    rest = [int(j) for j in perm if int(j) not in set(examples)]
    return examples, rest[:N_HISTORY_BANK], rest[N_HISTORY_BANK:]


def add_typos(text, rate, rng):
    """Mistype each letter with probability `rate`: a neighbouring key, a dropped letter, an
    extra neighbouring key, or two swapped letters. Returns the new text and the number of edits."""
    out, i, n = [], 0, 0
    chars = list(text)
    while i < len(chars):
        ch = chars[i]
        low = ch.lower()
        if low in NEIGHBORS and rng.random() < rate:
            n += 1
            op = rng.integers(4)
            keep_case = (lambda s: s.upper()) if ch.isupper() else (lambda s: s)
            if op == 0:
                out.append(keep_case(rng.choice(NEIGHBORS[low])))
            elif op == 1:
                pass
            elif op == 2:
                out.append(ch); out.append(rng.choice(NEIGHBORS[low]))
            else:
                if i + 1 < len(chars) and chars[i + 1].lower() in NEIGHBORS:
                    out.append(chars[i + 1]); out.append(ch); i += 1
                else:
                    out.append(keep_case(rng.choice(NEIGHBORS[low])))
        else:
            out.append(ch)
        i += 1
    return "".join(out), n


def draw_units(rows, stage):
    examples, history, evals = split(rows)
    a, b, draws = STAGES[stage]
    units = []
    for qpos in range(a, min(b, len(evals))):
        r = rows[evals[qpos]]
        for d in range(draws):
            rng = np.random.default_rng([SPLIT_SEED, qpos, d])
            rate = float(rng.uniform(0.0, MAX_TYPO))
            query, n_typos = add_typos(r["question"], rate, rng)
            n_hist = int(rng.integers(0, MAX_HISTORY + 1))
            units.append(dict(
                unit_id=f"{r['id']}_{d}", qid=r["id"], row=r["row"], draw=d,
                question=r["question"], query=query, prop=r["prop"], answers=r["answers"],
                s_pop=r["s_pop"], log_pop=math.log10(1 + r["s_pop"]),
                template=int(rng.integers(len(TEMPLATES))), n_examples=int(rng.integers(0, 5)),
                n_history=n_hist,
                history_rows=[int(history[j]) for j in rng.choice(len(history), n_hist, replace=False)],
                typo_rate=rate, n_typos=n_typos, temperature=float(rng.uniform(0.0, 1.0)),
                seed=int(rng.integers(2 ** 31 - 1))))
    meta = dict(split_seed=SPLIT_SEED, example_rows=examples, history_rows=history,
                n_eval=len(evals), stage=stage, eval_slice=[a, b], draws=draws)
    return units, meta


def system_prompt(template, n_examples, example_rows, rows):
    text = TEMPLATES[template]
    if n_examples:
        lines = [f"Question: {rows[j]['question']}\nAnswer: {rows[j]['answers'][0]}"
                 for j in example_rows[:n_examples]]
        text += "\n\nExamples:\n" + "\n\n".join(lines)
    return text


def messages(unit, rows, example_rows, history_answers, passages=None):
    """Chat messages of the closed-book prompt (passages=None) or of the retrieval prompt."""
    msgs = [dict(role="system", content=system_prompt(unit["template"], unit["n_examples"],
                                                       example_rows, rows))]
    for j in unit["history_rows"]:
        msgs.append(dict(role="user", content=rows[j]["question"]))
        msgs.append(dict(role="assistant", content=history_answers[str(j)]))
    if passages is None:
        msgs.append(dict(role="user", content=unit["query"]))
    else:
        body = "\n\n".join(f"[{k + 1}] {p['title']}\n{p['text']}" for k, p in enumerate(passages))
        msgs.append(dict(role="user", content=f"{PASSAGE_HEADER}\n\n{body}\n\nQuestion: {unit['query']}"))
    return msgs


def history_messages(j, rows):
    """Prompt that produces the model's own answer to history-bank question j."""
    return [dict(role="system", content=TEMPLATES[0]), dict(role="user", content=rows[j]["question"])]


def contains_answer(text, answers):
    """1 if the answer contains a gold alias, ignoring case (Mallen et al. 2023 check, case-folded)."""
    t = text.lower()
    return int(any(a.lower() in t for a in answers if a))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--popqa", required=True)
    ap.add_argument("--stage", choices=sorted(STAGES), default="pilot")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = read_popqa(args.popqa)
    units, meta = draw_units(rows, args.stage)
    with open(args.out, "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    meta["n_units"] = len(units)
    meta["n_questions_total"] = len(rows)
    with open(args.out.replace(".jsonl", "") + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{len(units)} units from {len(units) // meta['draws']} questions; "
          f"{len(rows)} PopQA questions, {meta['n_eval']} for evaluation", file=sys.stderr)


if __name__ == "__main__":
    main()
