"""Parse KFF/Georgetown CCF annual-survey PDF tables into chip_premiums.csv.

Run: /Users/zoudj/miniconda3/envs/srsd/bin/python -I build_chip_premiums.py
Reads data/raw/kff/*.pdf (untrusted; only passed to pdftotext as data).
"""
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw", "kff")

STATES = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
NAMES_BY_LEN = sorted(STATES, key=len, reverse=True)
FN = r"((?:\d{1,2}\s*,\s*)*\d{1,2})?"
ROW_RE = re.compile(r"^\s*(" + "|".join(NAMES_BY_LEN) + r")\s*" + FN + r"(?=\s{2,}|\s*$)(.*)$")
FOOTER_RE = re.compile(r"(?:Modern Era Medicaid|Policies as of January(?: \d{4})?|Cost[- ]Sharing Policies as of January \d{4})\s+(\d{1,3})\s*$")

# edition -> (elig pdf, elig table label, premium pdf, premium table label, edition label)
EDITIONS = {
    2013: ("2013_full.pdf", "Table 1", "2013_full.pdf", "Table 17", "Getting into Gear for 2014 (2012-2013 survey), Jan 2013"),
    2015: ("2015_t2.pdf", "Table 2", "2015_t14.pdf", "Table 14", "Modern Era Medicaid, Jan 2015"),
    2016: ("2016_t1.pdf", "Table 1", "2016_t16.pdf", "Table 16", "Jan 2016 report"),
    2017: ("2017_t1.pdf", "Table 1", "2017_t16.pdf", "Table 16", "Jan 2017 report"),
    2018: ("2018_t1.pdf", "Table 1", "2018_t15.pdf", "Table 15", "Jan 2018 report"),
    2019: ("2019_t1.pdf", "Table 1", "2019_t15.pdf", "Table 15", "Jan 2019 report"),
    2020: ("2020_t1.pdf", "Table 1", "2020_t14.pdf", "Table 14", "Jan 2020 report"),
}


def pdftext(name):
    out = subprocess.run(["pdftotext", "-layout", os.path.join(RAW, name), "-"],
                         capture_output=True, text=True).stdout
    return out


def parse_footnotes(lines):
    """Return {int: text} from the lines that follow the table body."""
    notes, cur, nxt = {}, None, 1
    for ln in lines:
        s = ln.strip()
        if not s or FOOTER_RE.search(ln) or re.match(r"^(Table \d+ Notes|TABLE \d+ NOTES)", s):
            continue
        m = re.match(r"^(\d{1,2})\.\s+(.*)", s)
        if m and int(m.group(1)) == nxt:
            cur = nxt
            nxt += 1
            notes[cur] = m.group(2)
        elif cur is not None:
            notes[cur] += " " + s
    return notes


def split_table(text):
    """Split pdftotext output into (body_lines, note_lines, page)."""
    lines = text.split("\n")
    end = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*SOURCE:", ln):
            end = i
            break
    if end is None:
        raise RuntimeError("no SOURCE line")
    body = lines[:end]
    rest = lines[end:]
    # skip the source/note lines up to the first numbered note
    page = None
    for ln in rest:
        m = FOOTER_RE.search(ln)
        if m:
            page = int(m.group(1))
            break
    return body, rest, page


def iter_state_rows(body):
    pend = None
    prev_blank_digits = None
    prev = ""
    for ln in body:
        m = ROW_RE.match(ln)
        if m:
            name, fn, rest = m.group(1), m.group(2), m.group(3)
            fns = [int(x) for x in re.findall(r"\d+", fn)] if fn else []
            if prev_blank_digits and not fn:
                fns = prev_blank_digits
            yield name, fns, rest, ln
            prev_blank_digits = None
        else:
            s = ln.strip()
            if s and re.fullmatch(r"\d{1,2}(\s*,\s*\d{1,2})*", s):
                prev_blank_digits = [int(x) for x in re.findall(r"\d+", s)]
            elif s:
                prev_blank_digits = None
            yield None, None, None, ln


def fn_text(fns, notes):
    return " | ".join(f"[{n}] {notes[n]}" for n in fns if n in notes)


PRICE = r"\$[\d,]+(?:\.\d+)?"
CELL_RE = re.compile(r"N/A|--|" + PRICE + r"(?:\s*[|/lI]\s*" + PRICE + r")*")


def num(cell):
    m = re.search(r"\$([\d,]+(?:\.\d+)?)", cell)
    return float(m.group(1).replace(",", "")) if m else None


def parse_premium(text):
    body, rest, page = split_table(text)
    notes = parse_footnotes(rest)
    unit = None
    out = {}
    for name, fns, rem, ln in iter_state_rows(body):
        if name is None:
            u = ln.strip().lower()
            if re.match(r"^(monthly|quarterly|annual) payments", u):
                unit = re.match(r"^((?:monthly|quarterly|annual) payments)", u).group(1)
            elif u.startswith("no premiums"):
                unit = "none"
            continue
        rem2 = rem.replace(" l ", "|")
        cells = CELL_RE.findall(rem2)
        tail = CELL_RE.sub("", rem2).strip()
        tail = re.sub(r"[|\s]+$", "", tail).strip()
        out[name] = dict(unit=unit, cells=[c.replace(" ", "") for c in cells], tail=tail,
                         fns=fns, note=fn_text(fns, notes), notes=notes, line=ln.strip())
    return out, page, notes


def parse_elig(text):
    body, rest, page = split_table(text)
    notes = parse_footnotes(rest)
    tok = re.compile(r"\d{2,3}%(?:\s*-\s*\d{2,3}%)?(?:\s*\(closed\))?")
    rows = {}
    centers = []
    for name, fns, rem, ln in iter_state_rows(body):
        if name is None:
            continue
        pos = ln.index(rem) if rem else len(ln)
        toks = []
        for m in tok.finditer(ln, pos if False else 0):
            if m.start() < ln.find(name) + len(name):
                continue
            toks.append((m.group(0), (m.start() + m.end()) / 2))
        rows[name] = dict(toks=toks, fns=fns, note=fn_text(fns, notes))
        centers += [c for _, c in toks]
    centers.sort()
    clusters, cur = [], [centers[0]]
    for c in centers[1:]:
        if c - cur[-1] > 4:
            clusters.append(cur)
            cur = [c]
        else:
            cur.append(c)
    clusters.append(cur)
    mids = [sum(c) / len(c) for c in clusters]
    if len(mids) != 8:
        raise RuntimeError(f"expected 8 column clusters, got {len(mids)}: {mids}")
    for name, r in rows.items():
        cols = [""] * 8
        for t, c in r["toks"]:
            j = min(range(8), key=lambda k: abs(mids[k] - c))
            if cols[j]:
                raise RuntimeError(f"two tokens in one column for {name}")
            cols[j] = t
        r["cols"] = cols
    return rows, page, notes


def pct(s):
    m = re.match(r"(\d+)%", s) if s else None
    return int(m.group(1)) if m else ""


def pct_hi(s):
    ms = re.findall(r"(\d+)%", s) if s else []
    return int(ms[-1]) if ms else ""


def income_levels():
    return [("151", 151), ("201", 201), ("251", 251), ("301", 301), ("351", 351)]


def main():
    rows_out = []
    meta = {}
    for year, (epdf, elab, ppdf, plab, label) in EDITIONS.items():
        if not (os.path.exists(os.path.join(RAW, epdf)) and os.path.exists(os.path.join(RAW, ppdf))):
            print("skip", year, file=sys.stderr)
            continue
        etext, ptext = pdftext(epdf), pdftext(ppdf)
        if year == 2013:  # full report: slice the right table pages
            etext = slice_table(etext, "Table 1\n", "Table 2\n") if False else etext
        elig, epage, enotes = parse_elig(etext)
        prem, ppage, pnotes = parse_premium(ptext)
        if year == 2020:
            epage, ppage = "34 (pdf page of full report)", "64 (pdf page of full report)"
        meta[year] = dict(epage=epage, ppage=ppage, enote1=enotes.get(1, ""), pnotes=pnotes)
        for st, code in STATES.items():
            e = elig.get(st)
            p = prem.get(st)
            if e is None or p is None:
                print(f"MISSING {year} {st} elig={e is not None} prem={p is not None}", file=sys.stderr)
                continue
            c = e["cols"]
            upper = pct(c[0])
            r = dict(year=year, state=code,
                     medicaid_0_1=pct(c[1]), medicaid_1_5=pct(c[3]), medicaid_6_18=pct(c[5]),
                     chip_separate=pct(c[7]), chip_upper=upper,
                     chipfunded_0_1=c[2], chipfunded_1_5=c[4], chipfunded_6_18=c[6],
                     closed_flag="closed" if "(closed)" in (c[0] + c[7]) else "")
            # premiums
            cells = p["cells"]
            raw = cells[:5]
            levels = [151, 201, 251, 301, 351]
            vals = []
            if p["unit"] == "none":
                for lv in levels:
                    vals.append(0 if (upper != "" and upper >= lv - 1) else "")
            else:
                for i in range(5):
                    cell = raw[i] if i < len(raw) else ""
                    v = num(cell) if cell and cell != "N/A" else ""
                    vals.append(v)
            for i, lv in enumerate(["151", "201", "251", "301"]):
                r["premium_" + lv] = vals[i]
            r["premium_351"] = vals[4]
            r["premium_raw"] = " ; ".join(raw) if p["unit"] != "none" else "--"
            r["premium_unit"] = {"monthly payments": "monthly payments", "quarterly payments": "quarterly payments",
                                 "annual payments": "annual payments", "none": "none (no premiums or enrollment fees)"}.get(p["unit"], p["unit"])
            r["family_max"] = p["tail"]
            r["elig_notes"] = e["note"]
            r["notes"] = p["note"]
            r["source"] = f"{label}; {plab} p.{ppage}; {elab} p.{epage}"
            rows_out.append(r)
    cols = ["year", "state", "medicaid_0_1", "medicaid_1_5", "medicaid_6_18", "chip_separate", "chip_upper",
            "chipfunded_0_1", "chipfunded_1_5", "chipfunded_6_18", "closed_flag",
            "premium_151", "premium_201", "premium_251", "premium_301", "premium_351", "premium_raw",
            "premium_unit", "family_max", "notes", "elig_notes", "source"]
    with open(os.path.join(HERE, "chip_premiums.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    for y, m in meta.items():
        print(y, "elig p.", m["epage"], "prem p.", m["ppage"], "| elig note 1:", m["enote1"][:300])
    print(len(rows_out), "rows")


if __name__ == "__main__":
    main()
