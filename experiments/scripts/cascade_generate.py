"""One model's answers to every cascade unit with vLLM (manuscript online_settings.tex, 4.2).

Run once per model. The small model's average surprisal is the score Q and its answer gives Y(0);
the large model's answer gives Y(1). One run of the large model serves every small model, because
the prompts are the same. Log-probabilities are the model's raw ones (before temperature), as in
popqa_generate.py. Answers are written in chunks, and a rerun with the same --out skips the units
already there, so a job that hits its time limit can be resubmitted.

Stored per unit: the answer, why it stopped, token counts, q_all (the average surprisal of all
answer tokens), q_text (without the end-of-answer token), q_final (the total surprisal from the
last "Answer:" on) and, with --keep-logprobs, every token's log-probability.

Usage (in ~/envs/llm on a GPU node):
  python cascade_generate.py --inputs inputs_pilot.json --units units_pilot.jsonl \
      --model <Qwen3-4B dir> --out answers_4b.jsonl --keep-logprobs
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cascade_units as cu  # noqa: E402
import popqa_generate as pg  # noqa: E402


def make_llm(args):
    from vllm import LLM
    kw = dict(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=0,
              tensor_parallel_size=args.gpus, generation_config="vllm", logprobs_mode="raw_logprobs")
    return LLM(**kw)


def final_surprisal(out):
    """Total surprisal of the tokens from the last 'Answer:' on; None if the marker is absent."""
    c = out.outputs[0]
    toks = [(d[t].decoded_token or "", float(d[t].logprob)) for t, d in zip(c.token_ids, c.logprobs or [])]
    at = "".join(t for t, _ in toks).rfind("Answer:")
    if at < 0:
        return None
    pos, total = 0, 0.0
    for t, lp in toks:
        pos += len(t)
        if pos > at:
            total -= lp
    return total


def done_units(path):
    """Units already answered in an earlier run; a half-written last line is dropped."""
    if not os.path.exists(path):
        return set()
    good = []
    with open(path) as f:
        for line in f:
            try:
                good.append((json.loads(line)["unit_id"], line))
            except (json.JSONDecodeError, KeyError):
                break
    with open(path, "w") as f:
        f.writelines(line if line.endswith("\n") else line + "\n" for _, line in good)
    return {u for u, _ in good}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-logprobs", action="store_true", help="store every token's log-probability (small models)")
    ap.add_argument("--dtype", default="bfloat16", help="'auto' for the quantized large model")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="first n units only (tests)")
    ap.add_argument("--shard", default=None, metavar="k/n", help="units k, k + n, k + 2n, ... only (k from 0)")
    args = ap.parse_args(argv)

    inputs = cu.read_json(args.inputs)
    units = cu.read_jsonl(args.units)
    if args.limit:
        units = units[:args.limit]
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        if not 0 <= k < n:
            ap.error(f"--shard {args.shard}: k must be between 0 and n - 1")
        units = units[k::n]
    done = done_units(args.out)
    todo = [u for u in units if u["unit_id"] not in done]
    print(f"{len(units)} units, {len(done)} already answered", file=sys.stderr)
    t0 = time.time()
    llm = make_llm(args)
    tok = llm.get_tokenizer()
    special_ids = set(tok.all_special_ids)
    t1 = time.time()
    n_prompt = n_gen = n_cut = 0
    with open(args.out, "a") as f:
        for a in range(0, len(todo), args.chunk):
            part = todo[a:a + args.chunk]
            outs = llm.generate([pg.render(tok, cu.messages(u, inputs)) for u in part],
                                [pg.sampling(u["temperature"], u["seed"], args.max_tokens) for u in part])
            for u, o in zip(part, outs):
                r = pg.answer_record(o, special_ids)
                rec = dict(unit_id=u["unit_id"], answer=r["text"], finish=r["finish"], n_prompt=r["n_prompt"],
                           n_gen=r["n_gen"], q_all=r["q_all"], q_text=r["q_text"], q_final=final_surprisal(o))
                if args.keep_logprobs:
                    rec.update(logprobs=[round(x, 5) for x in r["logprobs"]], token_ids=r["token_ids"])
                f.write(json.dumps(rec) + "\n")
                n_prompt += r["n_prompt"]; n_gen += r["n_gen"]; n_cut += r["finish"] == "length"
            f.flush()
            print(f"{a + len(part)} of {len(todo)} units, {time.time() - t1:.0f} s", file=sys.stderr, flush=True)
    sec = time.time() - t1
    import torch
    import vllm
    info = dict(units=len(todo), model=args.model, vllm=vllm.__version__, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), gpus=args.gpus, dtype=args.dtype, max_tokens=args.max_tokens,
                seconds_load=round(t1 - t0, 1), seconds_generate=round(sec, 1), prompt_tokens=n_prompt,
                generated_tokens=n_gen, cut_at_limit=n_cut, generated_tokens_per_s=round(n_gen / max(sec, 1e-9)))
    with open(args.out.replace(".jsonl", "") + f"_info{'_resumed' if done else ''}.json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), file=sys.stderr)


if __name__ == "__main__":
    main()
