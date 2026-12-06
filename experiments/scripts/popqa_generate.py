"""Both outcomes of every adaptive-retrieval unit with vLLM (manuscript online_settings.tex, 4.1).

For each unit: the closed-book answer (D = 0), whose average surprisal is the score Q, and the
answer with the retrieved passages (D = 1). Both use the unit's temperature and seed, so both
outcomes are reproducible. The model's own closed-book answers to the history-bank questions are
generated first (greedy, template 0, no examples) and cached, then used as the chat history.

Log-probabilities are the model's raw ones (before temperature), so the score is the model's
surprisal at the answer it gave. Stored per unit: the settings, the token log-probabilities of
the closed-book answer, Q, both answers and outcomes, token counts and timings.

Usage (in ~/envs/llm on a GPU node):
  python popqa_generate.py --popqa test.tsv --units units_pilot.jsonl \
      --passages passages_pilot.jsonl --model <Qwen3-8B dir> --out rows_pilot.jsonl
"""
import argparse
import json

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import popqa_units as pu  # noqa: E402


def make_llm(model, max_model_len, gpu_mem, seed):
    from vllm import LLM
    kw = dict(model=model, dtype="bfloat16", max_model_len=max_model_len,
              gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=seed,
              generation_config="vllm")
    for extra in ({"logprobs_mode": "raw_logprobs"}, {}):
        try:
            return LLM(**kw, **extra), extra.get("logprobs_mode", "vllm default")
        except TypeError as e:
            print(f"LLM(...) rejected {extra}: {e}", file=sys.stderr)
    raise RuntimeError("could not start vLLM")


def sampling(temperature, seed, max_tokens):
    from vllm import SamplingParams
    for top_k in (-1, 0):
        try:
            return SamplingParams(temperature=temperature, top_p=1.0, top_k=top_k, seed=seed,
                                  max_tokens=max_tokens, logprobs=1)
        except (ValueError, TypeError):
            continue
    raise RuntimeError("SamplingParams rejected top_k")


def render(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def answer_record(out, special_ids):
    """Text, token ids and the log-probability of each sampled token of one completion."""
    c = out.outputs[0]
    lps = []
    for tid, d in zip(c.token_ids, c.logprobs or []):
        lps.append(float(d[tid].logprob))
    ids = list(c.token_ids)
    text_lp = [lp for tid, lp in zip(ids, lps) if tid not in special_ids]
    return dict(text=c.text, token_ids=ids, logprobs=lps, finish=c.finish_reason,
                n_prompt=len(out.prompt_token_ids), n_gen=len(ids),
                q_all=-sum(lps) / len(lps) if lps else float("nan"),
                q_text=-sum(text_lp) / len(text_lp) if text_lp else float("nan"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--popqa", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--passages", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--history-cache", default=None)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="first n units only (tests)")
    args = ap.parse_args(argv)

    rows = pu.read_popqa(args.popqa)
    examples, history_bank, _ = pu.split(rows)
    units = [json.loads(l) for l in open(args.units)]
    if args.limit:
        units = units[:args.limit]
    passages = {}
    for l in open(args.passages):
        r = json.loads(l)
        passages[r["unit_id"]] = r
    t0 = time.time()
    llm, lp_mode = make_llm(args.model, args.max_model_len, args.gpu_mem, seed=0)
    tok = llm.get_tokenizer()
    special_ids = set(tok.all_special_ids)
    t1 = time.time()

    # 1. the model's own answers to the history-bank questions (greedy), cached across runs
    cache_path = args.history_cache or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                                    "history_answers.json")
    hist = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    need = sorted({j for u in units for j in u["history_rows"] if str(j) not in hist})
    if need:
        outs = llm.generate([render(tok, pu.history_messages(j, rows)) for j in need],
                            [sampling(0.0, 0, args.max_tokens)] * len(need))
        for j, o in zip(need, outs):
            hist[str(j)] = o.outputs[0].text.strip()
        json.dump(hist, open(cache_path, "w"), indent=0)
    t2 = time.time()

    # 2. both prompts of every unit; both use the unit's temperature and seed
    prompts, params, n_hist_tokens = [], [], []
    for u in units:
        ps = passages[u["unit_id"]]["passages"]
        p0 = render(tok, pu.messages(u, rows, examples, hist))
        p1 = render(tok, pu.messages(u, rows, examples, hist, passages=ps))
        sp = sampling(u["temperature"], u["seed"], args.max_tokens)
        prompts += [p0, p1]; params += [sp, sp]
        no_hist = dict(u, history_rows=[])
        n_hist_tokens.append(len(tok(p0)["input_ids"]) - len(tok(render(tok, pu.messages(no_hist, rows, examples, hist)))["input_ids"]))
    t3 = time.time()
    outs = llm.generate(prompts, params)
    t4 = time.time()

    n_prompt = n_gen = 0
    with open(args.out, "w") as f:
        for i, u in enumerate(units):
            a0 = answer_record(outs[2 * i], special_ids)
            a1 = answer_record(outs[2 * i + 1], special_ids)
            n_prompt += a0["n_prompt"] + a1["n_prompt"]; n_gen += a0["n_gen"] + a1["n_gen"]
            pr = passages[u["unit_id"]]
            row = dict(u, history_tokens=n_hist_tokens[i],
                       Q=a0["q_all"], Q_text=a0["q_text"],
                       Y0=pu.contains_answer(a0["text"], u["answers"]),
                       Y1=pu.contains_answer(a1["text"], u["answers"]),
                       answer0=a0["text"], answer1=a1["text"],
                       logprobs0=a0["logprobs"], token_ids0=a0["token_ids"],
                       q1_all=a1["q_all"], finish0=a0["finish"], finish1=a1["finish"],
                       n_prompt0=a0["n_prompt"], n_prompt1=a1["n_prompt"],
                       n_gen0=a0["n_gen"], n_gen1=a1["n_gen"],
                       answer_in_passages=pr["answer_in_passages"],
                       answer_in_passages_clean=pr["answer_in_passages_clean"],
                       docids=[p["docid"] for p in pr["passages"]])
            f.write(json.dumps(row) + "\n")
    import vllm
    import torch
    info = dict(units=len(units), model=args.model, vllm=vllm.__version__, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), logprobs_mode=lp_mode,
                max_tokens=args.max_tokens, history_answers=len(need),
                seconds_load=round(t1 - t0, 1), seconds_history=round(t2 - t1, 1),
                seconds_prompts=round(t3 - t2, 1), seconds_generate=round(t4 - t3, 1),
                prompt_tokens=n_prompt, generated_tokens=n_gen,
                prompt_tokens_per_s=round(n_prompt / max(t4 - t3, 1e-9)))
    json.dump(info, open(args.out.replace(".jsonl", "") + "_info.json", "w"), indent=1)
    print(json.dumps(info), file=sys.stderr)


if __name__ == "__main__":
    main()
