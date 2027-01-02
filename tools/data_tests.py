#!/usr/bin/env python3
"""History of a data source, and the tests started from the data page.

The status page (``tools/dashboard.py``) calls this script; each command prints one JSON object.

    python tools/data_tests.py history ID      # everything on record for a source, newest first
    python tools/data_tests.py start           # start a test (request on stdin); returns its run id
    python tools/data_tests.py tests ID        # the saved tests of a source, and the running one if any
    python tools/data_tests.py state RUN       # progress or result of a test
    python tools/data_tests.py stop RUN        # stop a running test
    python tools/data_tests.py file PATH       # may the page open this file? its full path and kind
    python tools/data_tests.py unmatched       # saved runs that the history does not place

The history is read at the moment it is asked for: the records in ``experiments/datasets/catalog/``,
the research log, the notes, the scripts, and the saved runs under ``experiments/runs/`` and
``../outputs/`` (on this computer only). ``catalog/history.json`` says which words and which runs
belong to a source.

A test runs ``experiments/scripts/page_test.py`` with the project's Python, one at a time, and is
saved in ``experiments/runs/page_tests/<source>/``. What can be tested is in ``catalog/tests.json``.
Nothing here starts a test by itself, and a test never changes a record or a verdict.
Standard library only.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import re
import secrets
import signal
import subprocess
import sys

CODE = pathlib.Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATASETS = CODE / "experiments" / "datasets"
RECORDS = DATASETS / "catalog"
RUNS = CODE / "experiments" / "runs"
OUTPUTS = ROOT / "outputs"
TESTS = RUNS / "page_tests"
PYTHON = os.environ.get("PERFRDD_PYTHON", "/Users/zoudj/miniconda3/envs/srsd/bin/python")
RUN_ID = re.compile(r"^[a-z0-9_]+/\d{8}-\d{6}-[0-9a-f]{4}$")
FLAT = {"two_score_apply", "dose_schedule", "false_line_test", "qct_poverty_line", "wiki_flag_lines"}  # one run per file
SHOWN = {".json", ".jsonl", ".csv", ".log", ".txt", ".out", ".md", ".png", ".pdf", ".py", ".sh"}
MAX_FILES = 40


def read(path):
    return path.read_text(encoding="utf-8", errors="replace")


def records(name):
    path = RECORDS / name
    return json.loads(read(path)) if path.exists() else None


def first_date(text):
    found = re.search(r"20\d\d-\d\d-\d\d", str(text or ""))
    return found[0] if found else ""


def day(path):
    return dt.date.fromtimestamp(path.stat().st_mtime).isoformat()


def link(path, label=None):
    """A file the page can open, named by its place under PerfRDD/."""
    return {"path": str(path.relative_to(ROOT)), "label": label or path.name, "size": path.stat().st_size}


# ---------------------------------------------------------------- history

def finder(source, words):
    """One regular expression for every way the log and the notes name a source."""
    return re.compile("|".join([rf"(?<![A-Za-z0-9_]){re.escape(source)}(?![A-Za-z0-9])", *words]), re.I)


def snippets(text, find, limit=3, width=230):
    """The first few passages that name the source, each cut at word borders."""
    flat, out, last = re.sub(r"\s+", " ", text.replace("**", "").replace("`", "")), [], -1
    for hit in find.finditer(flat):
        if hit.start() < last:
            continue
        start, last = max(0, hit.start() - 70), hit.start() + width
        piece = flat[start:last]
        piece = piece if start == 0 else "… " + piece.partition(" ")[2]
        out.append(piece if last >= len(flat) else piece.rpartition(" ")[0] + " …")
        if len(out) == limit:
            break
    return out


def log_items(find):
    for part in re.split(r"(?m)^## ", read(CODE / "RESEARCH_LOG.md"))[1:]:
        head, _, body = part.partition("\n")
        if not find.search(part):
            continue
        title = re.sub(r"^20\d\d-\d\d-\d\d\s*[-–—:]*\s*", "", head).strip()
        yield {"date": first_date(head), "kind": "log", "title": title, "text": snippets(body, find) or snippets(head, find),
               "full": body.strip()}


def note_items(record, find):
    """Markdown notes: those in the source's own folder, and shared notes that name the source."""
    own = [p for f in {record.get("folder"), record.get("data_folder")} if f
           for p in (DATASETS / f).rglob("*.md") if "data" not in p.relative_to(DATASETS / f).parts[:-1]]
    shared = [p for p in [*DATASETS.glob("*.md"), *(DATASETS / "simulations").rglob("*.md")] if p.name != "CATALOG.md"]
    for path in own + [p for p in shared if find.search(read(p))]:
        named = first_date(re.sub(r"(20\d\d)(\d\d)(\d\d)", r"\1-\2-\3", path.stem))
        mine = path in own
        yield {"date": named or committed(path) or day(path), "kind": "note",
               "title": f"{path.parent.name}/{path.name}" if mine else path.name,
               "text": [] if mine else snippets(read(path), find, 2), "links": [link(path)]}


def servable(name):
    """A file the page may open: a note, a script or a saved result, never data and never a web page."""
    path = (ROOT / name).resolve()
    inside = [base for base in (RUNS, OUTPUTS, DATASETS, CODE / "experiments" / "scripts") if base.resolve() in path.parents]
    if not inside or path.suffix not in SHOWN or not path.is_file() or any(p.startswith(".") for p in path.relative_to(ROOT).parts):
        raise ValueError("the page cannot open this file")
    if inside[0] == DATASETS and "data" in path.relative_to(DATASETS).parts[:-1]:
        raise ValueError("the page does not open data files")
    kind = {".png": "image/png", ".pdf": "application/pdf"}.get(path.suffix, "text/plain; charset=utf-8")
    return {"file": str(path), "kind": kind}


_committed = {}


def committed(path):
    """Date of the last commit of a file, or '' when git does not know it."""
    if not _committed:
        out = subprocess.run(["git", "-C", str(CODE), "log", "--format=@%as", "--name-only", "--", "experiments"],
                             capture_output=True, text=True, timeout=30).stdout
        when = ""
        for line in out.splitlines():
            if line.startswith("@"):
                when = line[1:]
            elif line:
                _committed.setdefault(line, when)
        _committed.setdefault("", "")
    return _committed.get(str(path.relative_to(CODE)), "")


def script_items(record, find):
    folder = record.get("folder")
    own = [p for p in (DATASETS / folder).rglob("*.py") if "data" not in p.relative_to(DATASETS / folder).parts[:-1]
           and p.name != "__init__.py"] if folder else []
    for path in own + sorted((CODE / "experiments" / "scripts").glob("*.py")):
        if path.stem in ("page_test", "page_test_setups"):       # the Test button itself names every source
            continue
        text = read(path)
        if path not in own and not find.search(text):
            continue
        doc = re.search(r'"""(.+?)(?:\n\s*\n|""")', text, re.S)
        when = committed(path)
        yield {"date": when or day(path), "kind": "script", "title": f"{path.parent.name}/{path.name}",
               "text": [re.sub(r"\s+", " ", doc[1]).strip()[:300]] if doc else [],
               "extra": "" if when else "Not committed yet", "links": [link(path)]}


def saved_files(rules=None):
    """Every saved run file as (path, name used in history.json). With ``rules``, whole folders
    that belong to no source (simulations, most of the files) are not opened."""
    for base, label in ((RUNS, "runs"), (OUTPUTS, "outputs")):
        for folder, inside, names in os.walk(base):
            if rules and folder == str(base):
                inside[:] = [d for d in inside if owners(f"{label}/{d}/", rules) != []]
            place = label + folder[len(str(base)):].replace(os.sep, "/")
            for name in names:
                if not name.startswith("."):
                    yield pathlib.Path(folder, name), f"{place}/{name}"


def owners(name, rules):
    """Sources a saved file belongs to; None when no rule places it."""
    for rule in rules["runs"]:
        hit = re.search(rule["match"], name)
        if hit:
            return [hit[1] if s == "$1" else s for s in rule["sources"]]
    return [] if any(re.search(rule["match"], name) for rule in rules["other"]) else None


def number(x):
    return f"{x:.4g}" if isinstance(x, (int, float)) else str(x)


def reading(path, source):
    """A line or two on what a saved result says, for the formats the scripts write. Else nothing."""
    if path.suffix != ".json" or path.stat().st_size > 3_000_000:
        return []
    try:
        return described(json.loads(read(path)), source)
    except (ValueError, KeyError, TypeError, AttributeError):      # another format: the file can still be opened
        return []


def described(data, source):
    out = []
    if isinstance(data, dict) and isinstance(data.get("point"), dict):          # two_score_apply
        for key, v in data["point"].items():
            if isinstance(v, dict) and "theta" in v:
                out.append(f"Cost {number(data.get('cost'))}, {key.replace('_', ' ')}: best rule "
                           f"{' and '.join(number(t) for t in v['theta'])}; at an end in {v['edge_rotations']} of 4 splits.")
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "route" in data[0]:   # binary_outcome_routes
        keep = {"gpa": ("gpa",), "chile_admission": ("chile",)}.get(source)
        for v in data:
            if keep is None or v.get("setting") in keep:
                out.append(f"{v['outcome']}, {v['route']}, cost {number(v.get('cost'))}: best threshold {number(v.get('cell', v['phi_pooled']))}"
                           f"{' (at an end)' if v.get('at_boundary') else ''}; effect at the threshold {number(v['effect_at_cutoff'])}.")
    elif isinstance(data, dict) and "differing_slopes" in data and "alpha_only" in data:         # differing_slopes_screen
        for key in ("alpha_only", "differing_slopes"):
            v = data[key]
            out.append(f"{key.replace('_', ' ')}: best threshold {number(v.get('phi_uj'))}{' (at an end)' if v.get('boundary_uj') else ''}.")
    elif isinstance(data, dict) and "readiness" in data:                                       # dose_schedule
        out.append(f"{data.get('note', '')}. Covariates explain {100 * data['readiness']['R2']:.0f}% of the score.")
    elif isinstance(data, dict) and "phi_star_zero_cost" in data:                              # screen_candidate
        out.append(f"Cost 0: best threshold {number(data['phi_star_zero_cost'])}; covariates explain "
                   f"{100 * data['first_stage_R2']:.0f}% of the score.")
    return out[:12]


def run_items(source, rules):
    groups = {}
    for path, name in saved_files(rules):
        if source not in (owners(name, rules) or []):
            continue
        parts = name.split("/")
        if parts[1] in FLAT and len(parts) == 3:
            stem = re.sub(r"^(log|redesign|figures)_", "", path.stem)
            key = f"{parts[1]}/{stem}"
        else:
            key = "/".join(parts[1:-1]) or path.stem
        groups.setdefault(key, []).append(path)
    for key, paths in groups.items():
        paths.sort(key=lambda p: (p.suffix != ".json", p.name))
        text = [line for p in paths[:3] for line in reading(p, source)][:12]
        results = any(p.suffix in (".json", ".csv", ".jsonl", ".md") for p in paths)
        shown = [p for p in paths if p.suffix in SHOWN]
        yield {"date": max(day(p) for p in paths), "kind": "run", "title": key, "text": text,
               "extra": "" if results else "Only a log or a figure was saved",
               "links": [link(p) for p in shown[:MAX_FILES]], "more": max(0, len(paths) - min(len(shown), MAX_FILES))}


def test_items(source):
    for path in sorted((TESTS / source).glob("*.json")) if (TESTS / source).is_dir() else []:
        data = state(f"{source}/{path.stem}")
        yield {"date": data["started"][:10], "time": data["started"], "kind": "test", "run": data["run"], "title": data.get("title", ""),
               "text": data.get("headline") or [data.get("error") or data.get("step", "")], "state": data["state"],
               "intervals": bool(data["request"].get("draws"))}


def history(source):
    record = next((r for r in records("sources.json") if r["id"] == source), None)
    if record is None:
        raise ValueError(f"there is no source called {source!r}")
    rules = records("history.json")
    find = finder(source, rules["words"].get(source, []))
    items = [*test_items(source), *log_items(find), *run_items(source, rules), *note_items(record, find), *script_items(record, find)]
    for e in record["evidence"]:
        items.append({"date": first_date(e.get("date")), "kind": "result", "title": e["check"], "text": [e["result"]],
                      "quote": e.get("quote", ""), "where": ", ".join(x for x in (e.get("file"), e.get("under")) if x)})
    for d in record.get("author_decisions", []):
        items.append({"date": first_date(d.get("date")), "kind": "decision", "title": d["decision"], "text": [],
                      "quote": d.get("quote", ""), "where": ", ".join(x for x in (d.get("file"), d.get("under")) if x)})
    for text in record.get("superseded", []):
        items.append({"date": max(re.findall(r"20\d\d-\d\d-\d\d", text), default=""), "kind": "corrected", "title": "", "text": [text]})
    order = ["test", "decision", "corrected", "result", "log", "run", "note", "script"]
    items.sort(key=lambda i: order.index(i["kind"]))
    items.sort(key=lambda i: i.get("time") or i["date"], reverse=True)
    return {"id": source, "items": items}


def unmatched():
    rules, left = records("history.json"), {}
    ids = {r["id"] for r in records("sources.json")}
    for _, name in saved_files():
        who = owners(name, rules)
        if name.startswith("runs/page_tests/"):
            continue
        if who is None or set(who) - ids:
            key = "/".join(name.split("/")[:3])
            left[key] = left.get(key, 0) + 1
    return {"unmatched": left}


# ---------------------------------------------------------------- tests

def check_request(data):
    """The request as the test script reads it. Raises ValueError on anything the page cannot send."""
    setups = {s["key"]: s for s in (records("tests.json") or {}).get(data.get("source"), {}).get("setups", [])}
    setup = setups.get(data.get("setup"))
    if setup is None:
        raise ValueError("this data set has no such test")
    names = [c["name"] for c in setup["covariates"]]
    extra = {c["name"] for c in setup["covariates"] if c.get("only_effect")}       # never predict the score
    out = {"source": data["source"], "setup": setup["key"]}
    chosen = data.get("covariates", names)
    if not isinstance(chosen, list) or set(chosen) - set(names):
        raise ValueError("a covariate is not one of this data set's")
    if not set(chosen) - extra:
        raise ValueError("choose at least one covariate: the method needs them to predict the score")
    out["covariates"] = [n for n in names if n in chosen or n in extra]
    varies = data.get("varies", [n for n in setup["varies"] if n in out["covariates"]])
    if not isinstance(varies, list) or set(varies) - set(out["covariates"]):
        raise ValueError("a covariate the effect changes with must also be used")
    out["varies"] = [n for n in names if n in varies]

    def number(value, what, low, high):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{what} must be a number")
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"{what} must be a number") from None
        if not low <= value <= high:
            raise ValueError(f"{what} must be between {low:g} and {high:g}")
        return value

    for field, what, low, high in (("trim", "the smallest chance of treatment", 0.005, 0.4), ("cost_lo", "the lowest cost", -1e12, 1e12),
                                   ("cost_hi", "the highest cost", -1e12, 1e12), ("seed", "the split number", 0, 10 ** 9),
                                   ("band", "the largest change from today's dose, as a share of it,", 0.01, 1), ("draws", "the number of resamples", 0, 999)):
        value = data.get(field) if field != "band" or setup.get("budget") else None
        if value is not None and value != "":
            value = number(value, what, low, high)
            out[field] = int(value) if field in ("seed", "draws") else value
    if out.get("draws") and out["draws"] < 40:
        raise ValueError("intervals need at least 40 resamples")
    if out.get("cost_lo") is not None and out.get("cost_hi") is not None and out["cost_lo"] >= out["cost_hi"]:
        raise ValueError("the lowest cost must be below the highest")
    ranges = data.get("range") or [[r["lo"], r["hi"]] for r in setup["ranges"]]
    if not isinstance(ranges, list) or len(ranges) != len(setup["ranges"]):
        raise ValueError("a range is missing")
    out["range"] = []
    for given, r in zip(ranges, setup["ranges"]):
        if not isinstance(given, list) or len(given) != 2:
            raise ValueError("a range needs a lowest and a highest value")
        low, high = (number(v, f"the range of {r['label']}", r["min"], r["max"]) for v in given)
        if low >= high:
            raise ValueError(f"the range of {r['label']} must run from low to high")
        out["range"].append([low, high])
    for field, allowed in (("model", setup["models"]), ("goal", ["higher", "lower"])):
        out[field] = data.get(field) or (setup["models"][0] if field == "model" else setup["goal"])
        if out[field] not in allowed:
            raise ValueError("this choice is not available here")
    return out, setup


def alive(run, pid):
    """True when process ``pid`` is the test ``run``: a process number can be used again."""
    done = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    return "page_test" in done.stdout and run in done.stdout


def file_of(run):
    if not RUN_ID.match(run):
        raise ValueError("not a test of this page")
    return TESTS / f"{run}.json"


def state(run):
    path = file_of(run)
    if not path.exists():
        raise ValueError("this test is not on this computer")
    data = json.loads(read(path))
    if data["state"] == "running" and data.get("pid") and not alive(run, data["pid"]):
        data = json.loads(read(path))                  # it may have finished in between
        if data["state"] == "running":
            log = path.with_suffix(".log")
            data.update(state="failed", error=(read(log).strip().splitlines() or ["it stopped without a message"])[-1] if log.exists() else "")
            put(path, data)
    return data


def put(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def running():
    marker = TESTS / "running.txt"
    if marker.exists():
        run = read(marker).strip()
        if RUN_ID.match(run) and file_of(run).exists() and state(run)["state"] == "running":
            return run
    return None


def start(data):
    request, setup = check_request(data)
    busy = running()
    if busy:
        raise ValueError(f"a test of {busy.split('/')[0]} is still running. Wait for it or stop it first")
    if not pathlib.Path(PYTHON).exists():
        raise ValueError(f"the project's Python is not at {PYTHON}")
    now = dt.datetime.now()
    run = f"{request['source']}/{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    path = file_of(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"run": run, "state": "running", "started": now.isoformat(timespec="seconds"), "title": setup["label"],
              "step": "Starting", "request": request}
    put(path, record)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with open(path.with_suffix(".log"), "w") as log:
        job = subprocess.Popen(["/usr/bin/nice", "-n", "5", PYTHON, "-m", "experiments.scripts.page_test", "run", run], cwd=CODE,
                               env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    (TESTS / "running.txt").write_text(run)
    return {"run": run, "pid": job.pid}


def stop(run):
    data = state(run)
    if data["state"] == "running" and data.get("pid"):
        try:
            os.killpg(data["pid"], signal.SIGTERM)     # its own group: start_new_session
        except ProcessLookupError:
            pass
        data.update(state="stopped", step="Stopped by you")
        put(file_of(run), data)
    return data


def main():
    command, *rest = sys.argv[1:] or [""]
    try:
        if command == "history" and rest:
            out = history(rest[0])
        elif command == "start":
            out = start(json.load(sys.stdin))
        elif command == "tests" and rest:
            out = {"items": sorted(test_items(rest[0]), key=lambda i: i["time"], reverse=True), "running": running()}
        elif command == "file" and rest:
            out = servable(rest[0])
        elif command == "state" and rest:
            out = state(rest[0])
        elif command == "stop" and rest:
            out = stop(rest[0])
        elif command == "unmatched":
            out = unmatched()
        else:
            print(__doc__)
            return 2
        print(json.dumps({"ok": True, **out}, ensure_ascii=False))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
