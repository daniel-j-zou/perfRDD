"""BM25 retrieval for the adaptive-retrieval units (manuscript online_settings.tex, Section 4.1).

For each unit, retrieve the top k passages of the Pyserini wikipedia-dpr-100w index (21,015,324
passages of 100 words) for the unit's query, which is the question as the user typed it, typos
included. Also retrieves for each clean question once, to show how much the typos cost retrieval.
Runs in ~/envs/bm25 (Pyserini 2.5.0 without its optional dependencies, Java 21).

Usage:
  python popqa_bm25.py --units units_pilot.jsonl --index <index dir> --out passages_pilot.jsonl
"""
import argparse
import json
import sys
import time


def load_searcher(index):
    try:
        from pyserini.search.lucene import LuceneSearcher
        s = LuceneSearcher(index)
        return s, "pyserini.LuceneSearcher"
    except ImportError as e:  # an optional dependency is missing; use the Java class directly
        print(f"LuceneSearcher import failed ({e}); using io.anserini.search.SimpleSearcher", file=sys.stderr)
        from pyserini.pyclass import autoclass

        class Direct:
            def __init__(self, path):
                self.object = autoclass("io.anserini.search.SimpleSearcher")(path)
                self.JArrayList = autoclass("java.util.ArrayList")

            def batch_search(self, queries, qids, k, threads):
                jq, ji = self.JArrayList(), self.JArrayList()
                for q, i in zip(queries, qids):
                    jq.add(q); ji.add(i)
                res = self.object.batch_search(jq, ji, int(k), int(threads))
                return {i: list(res.get(i)) for i in qids}

            def raw(self, docid):
                return self.object.doc_raw(docid)

        return Direct(index), "anserini.SimpleSearcher"


def raw_text(searcher, docid):
    if hasattr(searcher, "doc"):
        return searcher.doc(docid).raw()
    return searcher.raw(docid)


def parse_passage(raw):
    """wikipedia-dpr-100w documents are JSON with contents '"Title"\\ntext'."""
    contents = json.loads(raw)["contents"]
    title, _, text = contents.partition("\n")
    return title.strip().strip('"'), text.strip()


def contains_answer(text, answers):
    t = text.lower()
    return int(any(a.lower() in t for a in answers if a))


def retrieve(searcher, queries, k, threads, chunk=2000):
    """queries: dict id -> text. Returns dict id -> list of (docid, score)."""
    ids = list(queries)
    out = {}
    for s in range(0, len(ids), chunk):
        part = ids[s:s + chunk]
        hits = searcher.batch_search([queries[i] for i in part], part, k=k, threads=threads)
        for i in part:
            out[i] = [(h.docid, float(h.score)) for h in hits[i]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    units = [json.loads(l) for l in open(args.units)]
    t0 = time.time()
    searcher, how = load_searcher(args.index)
    t1 = time.time()
    unit_hits = retrieve(searcher, {u["unit_id"]: u["query"] for u in units}, args.k, args.threads)
    clean = {}
    for u in units:
        clean.setdefault(u["qid"], u["question"])
    clean_hits = retrieve(searcher, clean, args.k, args.threads)
    t2 = time.time()
    cache = {}

    def passage(docid):
        if docid not in cache:
            cache[docid] = parse_passage(raw_text(searcher, docid))
        return cache[docid]

    clean_hit = {}
    for qid, hits in clean_hits.items():
        ans = next(u["answers"] for u in units if u["qid"] == qid)
        clean_hit[qid] = max([contains_answer(" ".join(passage(d)), ans) for d, _ in hits] or [0])
    with open(args.out, "w") as f:
        for u in units:
            ps = []
            for docid, score in unit_hits[u["unit_id"]]:
                title, text = passage(docid)
                ps.append(dict(docid=docid, score=score, title=title, text=text))
            hit = max([contains_answer(p["title"] + " " + p["text"], u["answers"]) for p in ps] or [0])
            f.write(json.dumps(dict(unit_id=u["unit_id"], passages=ps, answer_in_passages=hit,
                                    answer_in_passages_clean=clean_hit[u["qid"]])) + "\n")
    t3 = time.time()
    print(json.dumps(dict(searcher=how, units=len(units), questions=len(clean), k=args.k,
                          threads=args.threads, seconds_load=round(t1 - t0, 1),
                          seconds_search=round(t2 - t1, 1), seconds_fetch=round(t3 - t2, 1))),
          file=sys.stderr)


if __name__ == "__main__":
    main()
