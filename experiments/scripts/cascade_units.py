"""Units of the model-cascade setting, learning to defer (manuscript online_settings.tex, 4.2).

A unit is a problem asked with randomized prompt settings. A small model answers it (D = 0) or
the query goes to a large model (D = 1); both see the same prompt, temperature and seed. This
module reads the problem sets, draws the problems and settings, and builds the chat messages. It
needs no GPU and no tokenizer. cascade_generate.py runs one model on the units, cascade_grade.py
grades the answers and cascade_screen.py reports the pilot checks.

Problem sets (each file is listed in experiments/cluster/README.md):
  gsm8k     GSM8K (Cobbe et al. 2021), MIT: word problems with a number as the answer. Evaluation
            problems are the test split first, then the train split.
  mmlu_pro  MMLU-Pro (Wang et al. 2024), MIT: multiple choice with up to ten options, 14 subjects.
The note names MATH as the harder set. Its Hugging Face repository is disabled after a DMCA
takedown notice (checked 2026-12-16), so MMLU-Pro takes its place.

Randomized settings, the note's list:
  temperature    uniform on [0, 1]
  context_words  uniform on 0, ..., 1500: words of unrelated Wikipedia passages placed before the
                 question (about 0 to 2,000 tokens)
  n_examples     0-4 worked examples in the system prompt: the first n of a fixed list of four
                 (per set for GSM8K, per subject for MMLU-Pro)
  template       one of four system prompts
With --no-context every context_words is 0 and the other settings keep their values. The pilot
(2026-12-16) found that the unrelated text does not move the score, so the pool leaves it out.

Usage:
  python cascade_units.py --data experiments/runs/cascade_data \
      --context experiments/runs/popqa_pilot/passages_pilot.jsonl \
      --stage pilot --outdir experiments/runs/cascade_pilot
  python cascade_units.py --data experiments/runs/cascade_data --no-context --sets gsm8k \
      --stage pool --outdir experiments/runs/cascade_pool
"""
import argparse
import json
import os
import re
import sys

import numpy as np

SPLIT_SEED = 20261216
SETS = ("gsm8k", "mmlu_pro")
N_EXAMPLES = 4
MAX_CONTEXT_WORDS = 1500
N_CONTEXT_BANK = 1500
STAGES = {"pilot": (0, 250, 8), "pool": (250, 5250, 4)}  # eval slice [a, b) per set, draws per problem
LETTERS = "ABCDEFGHIJ"

TEMPLATES = [
    "You are a helpful assistant. Solve the problem step by step.",
    "Answer the question below. Explain your reasoning briefly, then give the result.",
    "You are an expert tutor. Work through the question carefully before you answer.",
    "Think about the question, show the steps that matter, and then answer.",
]
FORMAT = {
    "gsm8k": "End with one line of the form \"Answer: N\", where N is a number without units.",
    "mmlu_pro": "End with one line of the form \"Answer: X\", where X is the letter of the correct option.",
}
CONTEXT_HEADER = "Background text (it may not be relevant):"


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def clean_gsm8k(solution):
    """Worked solution and final number of a GSM8K record ('... <<48/2=24>>24 ... #### 72')."""
    body, final = solution.rsplit("####", 1)
    body = re.sub(r"<<[^<>]*>>", "", body).strip()
    return body, final.strip().replace(",", "")


def clean_cot(text):
    """Reasoning of an MMLU-Pro validation record, without its opening and its last sentence."""
    t = re.sub(r"^\s*A:\s*Let's think step by step\.\s*", "", text.strip())
    return re.sub(r"\s*The answer is \(?[A-J]\)?\.?\s*$", "", t).strip()


def with_options(question, options):
    return question.strip() + "\n" + "\n".join(f"{LETTERS[k]}. {str(o).strip()}" for k, o in enumerate(options))


def read_gsm8k(data):
    import pandas as pd
    out = {}
    for split in ("test", "train"):
        df = pd.read_parquet(os.path.join(data, "gsm8k", f"{split}-00000-of-00001.parquet"))
        out[split] = []
        for i, (q, a) in enumerate(zip(df["question"], df["answer"])):
            work, gold = clean_gsm8k(a)
            out[split].append(dict(pid=f"gsm8k_{split}_{i}", set="gsm8k", category="gsm8k",
                                   question=q.strip(), gold=gold, work=work))
    return out


def read_mmlu_pro(data):
    import pandas as pd
    out = {}
    for split in ("test", "validation"):
        df = pd.read_parquet(os.path.join(data, "mmlu_pro", f"{split}-00000-of-00001.parquet"))
        out[split] = []
        for r in df.to_dict("records"):
            out[split].append(dict(pid=f"mmlu_pro_{split}_{r['question_id']}", set="mmlu_pro",
                                   category=r["category"], question=with_options(r["question"], list(r["options"])),
                                   gold=r["answer"], work=clean_cot(r.get("cot_content") or "")))
    return out


def eval_and_examples(data, name):
    """Evaluation problems of a set in seeded order, and its worked examples by category."""
    rng = np.random.default_rng([SPLIT_SEED, SETS.index(name)])
    if name == "gsm8k":
        d = read_gsm8k(data)
        train = [d["train"][j] for j in rng.permutation(len(d["train"]))]
        evals = [d["test"][j] for j in rng.permutation(len(d["test"]))] + train[N_EXAMPLES:]
        return evals, {"gsm8k": train[:N_EXAMPLES]}
    d = read_mmlu_pro(data)
    examples = {}
    for r in d["validation"]:
        examples.setdefault(r["category"], []).append(r)
    examples = {c: v[:N_EXAMPLES] for c, v in examples.items()}
    evals = [d["test"][j] for j in rng.permutation(len(d["test"]))]
    missing = {r["category"] for r in evals} - {c for c, v in examples.items() if len(v) == N_EXAMPLES}
    if missing:
        raise ValueError(f"no {N_EXAMPLES} worked examples for {sorted(missing)}")
    return evals, examples


def read_context(path):
    """Seeded sample of distinct Wikipedia passages, used as irrelevant context."""
    texts = {}
    with open(path) as f:
        for line in f:
            for p in json.loads(line)["passages"]:
                texts[p["docid"]] = p["text"]
    ids = sorted(texts)
    keep = np.random.default_rng([SPLIT_SEED, 99]).permutation(len(ids))[:N_CONTEXT_BANK]
    return [texts[ids[j]] for j in keep]


def draw_units(evals, name, stage, n_bank, context=True):
    a, b, draws = STAGES[stage]
    if b > len(evals):
        raise ValueError(f"{name}: stage {stage} needs {b} problems, the set has {len(evals)}")
    units = []
    for pos in range(a, b):
        for d in range(draws):
            rng = np.random.default_rng([SPLIT_SEED, SETS.index(name), pos, d])
            units.append(dict(
                unit_id=f"{evals[pos]['pid']}_{d}", pid=evals[pos]["pid"], set=name,
                category=evals[pos]["category"], draw=d,
                temperature=float(rng.uniform(0.0, 1.0)),
                context_words=int(rng.integers(0, MAX_CONTEXT_WORDS + 1)),
                n_examples=int(rng.integers(0, N_EXAMPLES + 1)),
                template=int(rng.integers(len(TEMPLATES))),
                context_ids=[int(j) for j in rng.choice(n_bank, 40, replace=False)],
                seed=int(rng.integers(2 ** 31 - 1))))
            if not context:                                         # after the draws, so the rest is unchanged
                units[-1].update(context_words=0, context_ids=[])
    return units


def context_text(unit, bank):
    """Exactly context_words words: whole passages in the unit's order, the last one cut."""
    left, parts = unit["context_words"], []
    for j in unit["context_ids"]:
        if left <= 0:
            break
        w = bank[j].split()[:left]
        parts.append(" ".join(w)); left -= len(w)
    if left > 0:
        raise ValueError(f"{unit['unit_id']}: context bank too short")
    return "\n\n".join(parts)


def messages(unit, inputs):
    """Chat messages of the unit; the small and the large model get the same ones."""
    name = unit["set"]
    text = f"{TEMPLATES[unit['template']]} {FORMAT[name]}"
    if unit["n_examples"]:
        ex = inputs["examples"][name][unit["category"]][:unit["n_examples"]]
        text += "\n\nExamples:\n" + "\n\n".join(
            f"Question: {e['question']}\n{e['work']}\nAnswer: {e['gold']}" for e in ex)
    ctx = context_text(unit, inputs["context"])
    q = f"Question: {inputs['problems'][unit['pid']]['question']}"
    return [dict(role="system", content=text),
            dict(role="user", content=f"{CONTEXT_HEADER}\n\n{ctx}\n\n{q}" if ctx else q)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="directory with gsm8k/ and mmlu_pro/ parquet files")
    ap.add_argument("--context", help="PopQA passages file, the source of the context")
    ap.add_argument("--no-context", action="store_true", help="no unrelated text in any prompt")
    ap.add_argument("--stage", choices=sorted(STAGES), default="pilot")
    ap.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args(argv)
    if args.no_context == bool(args.context):
        ap.error("give either --context or --no-context")
    bank = [] if args.no_context else read_context(args.context)
    inputs = dict(problems={}, examples={}, context=bank)
    units = []
    for name in args.sets:
        evals, examples = eval_and_examples(args.data, name)
        new = draw_units(evals, name, args.stage, len(bank) or N_CONTEXT_BANK, not args.no_context)
        used = {u["pid"] for u in new}
        inputs["problems"].update({r["pid"]: dict(question=r["question"], gold=r["gold"], category=r["category"])
                                   for r in evals if r["pid"] in used})
        inputs["examples"][name] = {c: [dict(question=e["question"], work=e["work"], gold=e["gold"]) for e in v]
                                    for c, v in examples.items()}
        units += new
        print(f"{name}: {len(new)} units from {len(used)} of {len(evals)} problems", file=sys.stderr)
    # a seeded shuffle, so that the first units (tests, a run cut short) cover both sets
    units = [units[j] for j in np.random.default_rng([SPLIT_SEED, 7]).permutation(len(units))]
    for u in units[:200]:
        messages(u, inputs)
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"units_{args.stage}.jsonl"), "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    inputs["meta"] = dict(split_seed=SPLIT_SEED, stage=args.stage, slice_and_draws=STAGES[args.stage],
                          sets=args.sets, n_units=len(units), n_context=len(bank))
    with open(os.path.join(args.outdir, f"inputs_{args.stage}.json"), "w") as f:
        json.dump(inputs, f)


if __name__ == "__main__":
    main()
