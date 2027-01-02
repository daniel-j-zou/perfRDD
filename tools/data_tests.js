/* "Test it" and "Everything tried" on the data page. Inlined by data_catalog.py; uses el(), D and served
   from data_catalog.html. The numbers come from experiments/scripts/page_test.py through tools/data_tests.py.
   It draws and reports; it never says whether a data set works. */

async function ask(path, body) {
  const how = body ? {method: "POST", headers: {"X-Dashboard": path.slice(1), "Content-Type": "application/json"}, body: JSON.stringify(body)} : {};
  const reply = await fetch(path, how), out = await reply.json();
  if (!out.ok) throw new Error(out.error);
  return out;
}

// ---------------------------------------------------------------- numbers and words

const number = (x, digits = 3) => {
  if (x === null || x === undefined) return "–";
  if (Math.abs(x) < 1e-9) return "0";
  const small = Math.abs(x) < 1e-4 || Math.abs(x) >= 1e12;
  return (small ? x.toExponential(1) : new Intl.NumberFormat("en-US", {maximumSignificantDigits: digits}).format(x)).replace("-", "−");
};
const count = x => x.toLocaleString("en-US");
const percent = x => x === null || x === undefined ? "–" : `${number(100 * x, 2)}%`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const upper = s => s[0].toUpperCase() + s.slice(1), lower = s => /^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s;
const sayTime = s => s < 50 ? `${Math.max(5, Math.ceil(s / 5) * 5)} seconds` : s < 5400 ? plural(Math.round(s / 60) || 1, "minute") : plural(Math.round(s / 3600), "hour");
const when = iso => new Date(iso).toLocaleString("en-US", {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});

// ---------------------------------------------------------------- charts

const svg = (tag, attrs, ...kids) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  node.append(...kids.flat().filter(x => x !== null && x !== undefined));
  return node;
};
function ticks(lo, hi, n) {
  const rough = (hi - lo) / n, power = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 2.5, 5, 10].map(m => m * power).find(s => s >= rough * .999);
  const out = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
/* One chart. marks: [{kind: "line"|"dots"|"bars"|"band", points: [[x, y], ...], look: css class}], rules: dashed
   lines {x or y, label}. tip(index) gives the lines of the tooltip for the nearest point of ``hover``. */
function chart({title, x, y, marks, rules = [], legend = [], hover = [], tip, height = 230, label}) {
  const W = 660, H = height, L = 62, R = 14, T = rules.some(r => "x" in r && r.label) ? 24 : 10, B = 42;
  const xs = marks.flatMap(m => m.points.map(p => p[0])), ys = marks.flatMap(m => m.points.flatMap(p => p.slice(1))).filter(v => v !== null);
  const bars = marks.find(m => m.kind === "bars"), half = bars && bars.points.length > 1 ? (bars.points[1][0] - bars.points[0][0]) / 2 : 0;
  let [x0, x1] = x.range || [Math.min(...xs) - half, Math.max(...xs) + half], [y0, y1] = y.range || [Math.min(...ys, ...(y.include || [])), Math.max(...ys, ...(y.include || []))];
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { const d = Math.abs(y0) || 1; y0 -= d / 2; y1 += d / 2; }
  if (!y.range) { const pad = .07 * (y1 - y0); y0 = y.include && y.include.includes(0) && y0 === 0 ? 0 : y0 - pad; y1 += pad; }
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => H - B - (v - y0) / (y1 - y0) * (H - B - T), inside = v => v >= x0 - 1e-9 && v <= x1 + 1e-9;
  const fmt = (v, t) => number(v, t.length > 1 && Math.abs(v) >= 1000 ? 6 : 4), tx = ticks(x0, x1, 6), ty = ticks(y0, y1, 4);
  const pic = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label || title});
  ty.forEach(v => pic.append(svg("line", {class: "grid", x1: L, x2: W - R, y1: Y(v), y2: Y(v)}), svg("text", {class: "tick", x: L - 8, y: Y(v) + 4, "text-anchor": "end"}, fmt(v, ty))));
  tx.forEach(v => pic.append(svg("text", {class: "tick", x: X(v), y: H - B + 18, "text-anchor": "middle"}, fmt(v, tx))));
  pic.append(svg("line", {class: "axis", x1: L, x2: W - R, y1: H - B, y2: H - B}), svg("text", {class: "name", x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle"}, x.label));
  for (const m of marks) {
    const at = m.points.filter(p => p[1] !== null && inside(p[0]));
    if (!at.length) continue;
    if (m.kind === "line") pic.append(svg("path", {class: "line " + (m.look || ""), d: "M" + at.map(p => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("L")}));
    if (m.kind === "band") pic.append(svg("path", {class: "band", d: "M" + [...at.map(p => [p[0], p[1]]), ...at.slice().reverse().map(p => [p[0], p[2]])].map(p => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("L") + "Z"}));
    if (m.kind === "dots") at.forEach(p => pic.append(svg("circle", {class: "dot " + (m.look || ""), cx: X(p[0]), cy: Y(p[1]), r: m.look === "split" ? 2.5 : 4.5})));
    if (m.kind === "bars") at.forEach(p => { const w = Math.max(2, (W - L - R) / m.points.length - 2), top = Math.min(Y(p[1]), H - B - 1); pic.append(svg("rect", {class: "fill", x: X(p[0]) - w / 2, y: top, width: w, height: H - B - top, rx: Math.min(3, w / 3)})); });
  }
  for (const r of rules) {
    if ("x" in r && inside(r.x)) pic.append(svg("line", {class: "rule " + (r.look || ""), x1: X(r.x), x2: X(r.x), y1: T, y2: H - B}),
      r.label ? svg("text", {class: "tick", x: Math.min(Math.max(X(r.x), L + 50), W - R - 50), y: 14, "text-anchor": "middle"}, r.label) : null);
    if ("y" in r && r.y >= y0 && r.y <= y1) pic.append(svg("line", {class: "rule", x1: L, x2: W - R, y1: Y(r.y), y2: Y(r.y)}), r.label ? svg("text", {class: "tick", x: W - R - 4, y: Y(r.y) - 6, "text-anchor": "end"}, r.label) : null);
  }
  const box = el("div", {class: "tip", hidden: ""}), cross = svg("line", {class: "cross", y1: T, y2: H - B, visibility: "hidden"}), holder = el("div", {class: "pic"}, pic, box);
  pic.append(cross);
  const show = at => {
    if (at < 0) { box.hidden = true; cross.setAttribute("visibility", "hidden"); return; }
    const px = X(hover[at]); cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    box.replaceChildren(...tip(at).map((t, i) => el("div", i ? {} : {class: "first"}, t))); box.hidden = false;
    const half = box.offsetWidth / 2, wide = holder.clientWidth; box.style.left = `${Math.min(Math.max(px / W * wide, half), wide - half)}px`;
  };
  if (hover.length && tip) {
    let now = -1;
    pic.setAttribute("tabindex", "0");
    pic.addEventListener("pointermove", ev => { const r = pic.getBoundingClientRect(), v = (ev.clientX - r.left) / r.width * W; now = hover.reduce((b, h, i) => inside(h) && Math.abs(X(h) - v) < Math.abs(b < 0 ? 1e9 : X(hover[b]) - v) ? i : b, -1); show(now); });
    pic.addEventListener("pointerleave", () => show(-1)); pic.addEventListener("blur", () => show(-1));
    pic.addEventListener("keydown", ev => { const d = {ArrowRight: 1, ArrowLeft: -1}[ev.key]; if (d) { ev.preventDefault(); now = Math.min(Math.max(now + d, 0), hover.length - 1); show(now); } });
  }
  return el("figure", {}, title ? el("figcaption", {}, title) : "", legend.length ? el("div", {class: "legend"}, legend.map(([look, t]) => el("span", {}, el("i", {class: look}), t))) : "", holder);
}

// ---------------------------------------------------------------- the results of a test

const SPLITS = [["key", "Average of the splits"], ["key split", "Each split"], ["key now", "Current threshold"]];

function threshold(part, k, unit, outcome) {
  const pm = (b, s, by = k) => `${number(by * b)} ± ${number(1.96 * by * s)}`, bins = part.bins.slice().sort((p, q) => p.x - q.x), b = part.bunching, out = [];
  out.push(el("h4", {}, part.label), el("table", {class: "small"}, el("tr", {}, ["Distance from the threshold", "Units", `Jump in ${outcome}${unit}`].map(t => el("th", {}, t))),
    part.jumps.map(j => el("tr", {}, el("td", {}, `within ${number(j.width)}`), el("td", {}, count(j.n)), el("td", {}, j.jump === null ? "too few units" : pm(j.jump, j.se))))));
  out.push(el("p", {class: "quiet fine"}, "± gives a 95% interval. The jump is the treated side minus the other side, from a straight line on each side."));
  const hover = bins.map(p => p.x), tip = i => [`${part.label}: ${number(bins[i].x, 4)}`, bins[i].y === null ? "Too few units for a mean" : `Mean ${number(k * bins[i].y)}${k === 1 ? "" : "%"}`, plural(bins[i].n, "unit").replace(/^\d+/, count(bins[i].n)), bins[i].treated ? "Treated side" : "Untreated side"];
  const step = bins.length > 1 ? (bins[1].x - bins[0].x) / 2 : 0, x = {label: part.label, range: [bins[0].x - step, bins[bins.length - 1].x + step]};
  const rules = [{x: part.at, label: `current threshold ${number(part.at, 5)}`}];
  out.push(chart({title: `Mean ${outcome}${k === 1 ? "" : " (%)"}, around the threshold`, x, y: {}, marks: [{kind: "dots", points: bins.map(p => [p.x, p.y === null ? null : k * p.y])}], rules, hover, tip}),
    chart({title: "Number of units", x, y: {include: [0]}, marks: [{kind: "bars", points: bins.map(p => [p.x, p.n])}], rules, hover, tip, height: 170}));
  const say = [];
  say.push(el("li", {}, el("b", {}, "Bunching. "), `${count(b.above)} units just inside the treated side and ${count(b.below)} just outside. `,
    b.log_jump === undefined ? "Too few units to compare the two sides formally." : `Difference in log height ${pm(b.log_jump, b.se, 1)}.`, b.distinct < 60 ? ` The score takes only ${b.distinct} values here, so read this with care.` : ""));
  const c = part.covariates;
  if (c) say.push(el("li", {}, el("b", {}, "Covariates. "), `${c.beyond_2se} of ${c.tested} jump by more than two standard errors; about ${number(.05 * c.tested, 2)} would by chance. `,
    `The outcome the covariates predict jumps by ${pm(c.predicted.jump, c.predicted.se)}${unit}. `,
    el("details", {}, el("summary", {}, "Largest jumps"), el("table", {class: "small"}, el("tr", {}, ["Covariate", "Jump, in standard deviations"].map(t => el("th", {}, t))), c.largest.map(v => el("tr", {}, el("td", {}, v.name), el("td", {}, pm(v.jump_sd, v.se_sd, 1))))))));
  if (part.false.length) say.push(el("li", {}, el("b", {}, "False thresholds. "), "Jumps at places where nothing changes: ", part.false.map(f => `${pm(f.jump, f.se)} at ${number(f.at, 4)}`).join("; ") + "."));
  out.push(el("ul", {}, say));
  return out;
}

function answers(t, res, setup) {
  /* The part that moves with the cost: readout, effect, best threshold, net gain, other rules. */
  const k = res.binary ? 100 : 1, unit = res.binary ? " points" : "", goal = t.request.goal || setup.goal, costs = res.costs, main = res.rules ? res.rules[0] : null, ci = res.intervals;
  const zero = costs.reduce((b, c, i) => Math.abs(c) < Math.abs(costs[b]) ? i : b, 0), out = el("div", {}), readout = el("output", {});
  const effect = goal === "higher" ? `Effect on “${setup.outcome}”` : `Reduction in “${setup.outcome}”`, per = setup.kind === "dose" ? `per unit of the dose (${setup.dose_unit})` : "per treated unit";
  const slider = el("input", {type: "range", min: 0, max: costs.length - 1, step: 1, value: zero, "aria-label": "Cost " + per});
  const edge = (d, v) => v.ends ? `The best threshold is at an end of the range searched (${number(d.lo, 5)} to ${number(d.hi, 5)}) in ${v.ends} of the 4 splits.` : "";
  const named = (r, v) => r.dims.map((d, j) => r.dims.length > 1 ? `${d.label} ${number(v.theta[j], 4)}` : number(v.theta[j], 4)).join("; ");
  const draw = {
    rule(i) {
      const v = main.best[i], c = k * costs[i], parts = [];
      parts.push(el("div", {class: "say"}, el("p", {}, el("b", {}, `Best threshold: ${named(main, v)}`), main.dims.length === 1 && main.dims[0].now !== null ? `. It is ${number(main.dims[0].now, 5)} now.` : "."),
        el("p", {}, "The four splits: ", v.splits.map(s => s.map(x => number(x, 4)).join(" and ")).join("; "), ". ", edge(main.dims[0], v)),
        ci ? el("p", {}, "95% interval: ", main.dims.map((d, j) => `${main.dims.length > 1 ? d.label + " " : ""}${number(ci.low[i][j], 4)} to ${number(ci.high[i][j], 4)}`).join("; "), ` (${ci.draws} resamples${ci.by_cluster ? ", units that repeat kept together" : ""}).`,
          ci.ends[i] >= 1 ? ` On average ${number(ci.ends[i], 2)} of 4 splits ended at an end of the range.` : "") : "",
        el("p", {}, `It would treat ${percent(v.share)} of the units studied; the current rule treats ${percent(res.share_now)}. Net gain over the current rule: ${number(k * v.gain)}${unit} per unit in the data.`)));
      for (const e of res.effect) if (e.bins.length) parts.push(chart({title: `${effect}${unit ? " (points)" : ""}, by ${lower(e.label)}`, x: {label: e.label}, y: {include: [0, c]},
        marks: [...[0, 1, 2, 3].map(s => ({kind: "line", look: "split", points: e.bins.map(b => [b.x, k * b.splits[s]])})), {kind: "line", points: e.bins.map(b => [b.x, k * b.mean])}, {kind: "dots", points: e.bins.map(b => [b.x, k * b.mean])}],
        rules: [{y: c, label: `cost ${number(c)}`}], legend: SPLITS.slice(0, 2), hover: e.bins.map(b => b.x), tip: j => [`${e.label} about ${number(e.bins[j].x, 4)}`, `Effect ${number(k * e.bins[j].mean)}${unit}`, "Splits: " + e.bins[j].splits.map(s => number(k * s)).join(", "), `${percent(e.bins[j].share)} of the data`]}));
      else parts.push(el("p", {class: "quiet"}, `${upper(e.label)}: too few units in the range to show the effect by score.`));
      main.dims.forEach((d, j) => parts.push(chart({title: `Best threshold at each cost: ${lower(d.label)}`, x: {label: `Cost ${per}${unit ? " (points)" : ""}`}, y: {range: [d.lo - .04 * (d.hi - d.lo), d.hi + .04 * (d.hi - d.lo)]},
        marks: [ci ? {kind: "band", points: costs.map((x, a) => [k * x, ci.low[a][j], ci.high[a][j]])} : null, ...[0, 1, 2, 3].map(s => ({kind: "line", look: "split", points: main.best.map((b, a) => [k * costs[a], b.splits[s][j]])})),
          {kind: "line", points: main.best.map((b, a) => [k * costs[a], b.theta[j]])}].filter(Boolean),
        rules: [...(d.now === null ? [] : [{y: d.now, label: `now ${number(d.now, 5)}`}]), {x: c, look: "here"}], legend: [...SPLITS, ...(ci ? [["key area", "95% interval"]] : [])],
        hover: costs.map(x => k * x), tip: a => [`Cost ${number(k * costs[a])}`, `Best ${number(main.best[a].theta[j], 4)}`, "Splits: " + main.best[a].splits.map(s => number(s[j], 4)).join(", "), ...(ci ? [`95% interval ${number(ci.low[a][j], 4)} to ${number(ci.high[a][j], 4)}`] : [])]})));
      if (res.curve) {
        const gain = res.curve.x.map((x, a) => k * (res.curve.u0[a] - costs[i] * res.curve.mass[a])), d = main.dims[0];
        parts.push(chart({title: `Net gain over the current rule at cost ${number(c)}${unit}, by threshold`, x: {label: d.label}, y: {include: [0]}, marks: [{kind: "line", points: res.curve.x.map((x, a) => [x, gain[a]])}],
          rules: [{x: d.now, label: `now ${number(d.now, 5)}`}], hover: res.curve.x, tip: a => [`Threshold ${number(res.curve.x[a], 4)}`, `Net gain ${number(gain[a])}${unit} per unit`]}));
      }
      if (res.rules.length > 1) parts.push(el("h4", {}, `Other kinds of rule at cost ${number(c)}${unit}`), el("table", {class: "small"}, el("tr", {}, ["Rule", "Best", "At an end", "Treated", "Net gain"].map(t => el("th", {}, t))),
        res.rules.map(r => el("tr", {}, el("td", {}, r.label), el("td", {}, named(r, r.best[i])), el("td", {}, `${r.best[i].ends} of 4`), el("td", {}, percent(r.best[i].share)), el("td", {}, number(k * r.best[i].gain) + unit)))));
      return parts;
    },
    dose(i) {
      const v = res.best[i], mid = res.bins.map(b => (b.lo + b.hi) / 2), parts = [], ends = v.ends.reduce((a, b) => a + b, 0), all = 3 * v.ends.length;
      parts.push(el("div", {class: "say"}, el("p", {}, el("b", {}, `Best ${setup.dose.toLowerCase()}: ${number(Math.min(...v.dose))} to ${number(Math.max(...v.dose))}`), ` (${setup.dose_unit}), depending on the score.`),
        el("p", {}, ends ? `In ${ends} of ${all} cases (score groups times splits) it is at an end of the doses considered.` : "It is inside the doses considered in every split.")));
      parts.push(chart({title: `Best ${setup.dose.toLowerCase()} by score (${setup.dose_unit})`, x: {label: setup.scores[0]}, y: {include: [res.doses[0], res.doses[res.doses.length - 1]]},
        marks: [ci ? {kind: "band", points: mid.map((m, j) => [m, ci.low[i][j], ci.high[i][j]])} : null, ...v.splits.map(s => ({kind: "line", look: "split", points: mid.map((m, j) => [m, s[j]])})), {kind: "line", look: "now", points: mid.map((m, j) => [m, res.bins[j].dose])},
          {kind: "line", points: mid.map((m, j) => [m, v.dose[j]])}, {kind: "dots", points: mid.map((m, j) => [m, v.dose[j]])}].filter(Boolean),
        legend: [["key", "Best dose"], ["key split", "Each split"], ["key now", "Average dose now"], ...(ci ? [["key area", "95% interval"]] : [])], hover: mid,
        tip: j => [`Score ${number(res.bins[j].lo)} to ${number(res.bins[j].hi)}`, `Best ${number(v.dose[j])}`, `Now ${number(res.bins[j].dose)}`, "Splits: " + v.splits.map(s => number(s[j])).join(", "), ...(ci ? [`95% interval ${number(ci.low[i][j])} to ${number(ci.high[i][j])}`] : [])]}));
      return parts;
    }};
  const update = () => { const i = Number(slider.value); readout.textContent = `${number(k * costs[i])}${unit}`; out.replaceChildren(...draw[res.kind === "dose" ? "dose" : "rule"](i).flat().filter(Boolean)); };
  slider.addEventListener("input", update); update();
  return [el("div", {class: "slide"}, el("label", {}, `Cost ${per}, in units of the outcome${unit ? " (percentage points)" : ""}: `, el("b", {}, readout), slider),
    el("p", {class: "quiet fine"}, "Moving this does not refit anything: the cost is not used in the fit. " + (res.kind === "dose" ? "More of the dose pays while the effect of one more unit is above the cost." : "Treating pays where the effect is above the cost."))), out];
}

function budgetCurve(t, res, setup) {
  /* The best dose curve at today's spending (page_test_budget.py): what it changes, the curve, who gains and who loses. */
  const title = el("h3", {}, "Best curve under today’s budget"), b = res.budget, q = t.request;
  if (setup.no_budget) return [title, el("p", {}, setup.no_budget)];
  if (!b) return setup.budget ? [title, el("p", {}, "This test was run before the budget curve was added. Run it again to see the curve.")] : [];
  const k = res.binary ? 100 : 1, unit = res.binary ? " points" : "", sign = (q.goal || setup.goal) === "higher" ? 1 : -1, show = gain => `${number(sign * k * gain)}${unit}`, dose = setup.dose.toLowerCase();
  const sd = res.intervals && res.intervals.budget_sd, time = setup.budget.startsWith("Total"), same = b.raised + b.lowered === 0;
  const parts = [title, el("p", {class: "quiet"}, `${setup.budget} The dose may only ${b.rising ? "rise" : "fall"} or stay level as the score goes up, as it does now, and it stays ${q.band ? `within ${percent(q.band)} of today’s` : "where the data have similar units with that dose"}.`)];
  const spending = `${time ? "Average spending per unit (dose times weeks)" : `Average ${dose}`}: ${number(b.spend_now, 4)} now, ${number(b.spend, 4)} under the best curve.`;
  parts.push(el("div", {class: "say"}, same ? el("p", {}, el("b", {}, "Today’s curve is kept."), " No other curve with the same spending that stays inside the data did better. ",
      b.supported < .5 ? `Only ${percent(b.supported)} of the units have enough similar units near their dose, so there was little to choose from.` : "") :
    [el("p", {}, el("b", {}, `Change in “${setup.outcome}”: ${show(b.gain)}`), sd ? ` (95% interval ${number(k * (sign * b.gain - 1.96 * sd))} to ${number(k * (sign * b.gain + 1.96 * sd))})` : "",
      `. The average is ${number(k * setup.mean)}${res.binary ? "%" : ""} now. This is measured on units that were not used to choose the curve; on the units that chose it, it would look like ${show(b.own)}.`),
    el("p", {}, `${plural(b.halvings, "random halving")} of the data: `, b.each.map(show).join("; "), "."),
    el("p", {}, `The dose goes up for ${percent(b.raised)} of the units and down for ${percent(b.lowered)}. ${spending}`)],
    b.explained < .95 ? el("p", {}, `The score explains ${percent(b.explained)} of today’s differences in the dose. Both curves give everyone with the same score the same dose, so the comparison is about the shape only. Against the doses people really got, the change is ${show(b.gain_actual)}.`) : ""));
  parts.push(chart({title: `${setup.dose} by score (${setup.dose_unit}), same spending`, x: {label: setup.scores[0]}, y: {},
    marks: [...b.halves.map(h => ({kind: "line", look: "split", points: b.x.map((x, j) => [x, h[j]])})), {kind: "line", look: "now", points: b.x.map((x, j) => [x, b.today[j]])}, {kind: "line", points: b.x.map((x, j) => [x, b.best[j]])}],
    legend: [["key", "Best curve"], ["key split", "Chosen on each half"], ["key now", b.explained < .95 ? "Today, on average" : "Today"]], hover: b.x,
    tip: j => [`Score ${number(b.x[j])}`, `Best ${number(b.best[j])}`, `Now ${number(b.today[j])}`]}));
  const rows = b.steps ? b.groups.filter(g => Math.abs(g.best - g.now) > 1e-6) : b.groups;
  if (!same) parts.push(el("div", {class: "wide"}, el("table", {class: "small"}, el("tr", {}, [setup.scores[0], "Share of units", "Now", "Best curve", `Change in the outcome for them${res.binary ? " (points)" : ""}`].map(h => el("th", {}, h))),
      rows.map(g => el("tr", {}, el("td", {}, `${number(g.lo)} to ${number(g.hi)}`), el("td", {}, percent(g.share)), el("td", {}, number(g.now)), el("td", {}, number(g.best)), el("td", {}, number(sign * k * g.gain)))))),
    rows.length < b.groups.length ? el("p", {class: "quiet fine"}, "Groups whose dose stays the same are left out.") : "");
  parts.push(el("p", {class: "quiet fine"}, `The data are split in two at random. A curve is chosen on one half and checked on the other, both ways. The best curve is the average of the ${2 * b.halvings} curves chosen. The check guards against luck, not against a wrong model. Units without similar units in the data at their new dose count as unchanged.`));
  return parts;
}

function doseEffects(res, setup, goal) {
  const k = res.binary ? 100 : 1, show = res.shown, few = (i, j) => res.covered[i][j] < .5, wild = (i, j) => res.widest && Math.abs(res.effect_by_dose[i][j]) > res.widest;
  return [el("h4", {}, `${goal === "higher" ? "Change" : "Reduction"} in “${setup.outcome}” against a dose of ${number(res.reference)}${res.binary ? " (percentage points)" : ""}`), el("div", {class: "wide"}, el("table", {class: "small"},
    el("tr", {}, el("th", {}, setup.scores[0]), show.map(j => el("th", {}, `${number(res.doses[j])} ${setup.dose_unit === "%" ? "%" : ""}`))),
    res.bins.map((b, i) => el("tr", {}, el("td", {}, `${number(b.lo)} to ${number(b.hi)}`), show.map(j => el("td", few(i, j) ? {class: "quiet"} : {}, `${number(k * res.effect_by_dose[i][j])} (${number(k * res.spread[i][j], 2)})${few(i, j) ? " *" : ""}${wild(i, j) ? " †" : ""}`)))))),
    el("p", {class: "quiet fine"}, `In brackets: spread over the three splits.${res.bins.some((b, i) => show.some(j => few(i, j))) ? " * For fewer than half of these units does the data have similar units that got this dose, so the number is an extrapolation." : ""}${res.bins.some((b, i) => show.some(j => wild(i, j))) ? " † Larger than the whole spread of the outcome in the data, so the fit is not reliable there." : ""}`)];
}

function report(t, setup, again) {
  const res = t.result, k = res.binary ? 100 : 1, unit = res.binary ? " (%)" : "", q = t.request, used = q.covariates || setup.covariates, all = setup.covariates.filter(c => !c.only_effect).length;
  const settings = [`${count(res.n)} units`, res.treated === null ? "" : `${percent(res.treated)} treated`, `${used.length >= setup.covariates.length ? "all" : used.length + " of"} ${all} covariates`,
    q.trim ? `smallest chance of treatment ${percent(q.trim)}, which keeps ${percent(res.window_share)} of the data (about ${count(Math.round(res.window_share * res.n))} units)` : "", setup.models.length > 1 ? `${q.model} model` : "", `split ${q.seed ?? setup.seed}`];
  const parts = [el("p", {class: "quiet"}, settings.filter(Boolean).join(" · "))];
  parts.push(el("h3", {}, "How well the covariates predict the score"), el("p", {}, res.r2.map(r => `${r.score}: ${percent(r.r2)} of its variation.`).join(" ") + " The method compares units with the same unexplained part of the score, so it needs the covariates to move the score."));
  if (res.around) parts.push(el("h3", {}, "At the current threshold"), ...res.around.flatMap(a => threshold(a, k, res.binary ? " (points)" : "", setup.outcome)),
    setup.kind === "two" && res.around.length > 1 ? el("p", {class: "quiet fine"}, "Each threshold is checked among the units where the other score does not already decide the treatment.") : "");
  if (res.kind === "dose") parts.push(...budgetCurve(t, res, setup));
  parts.push(el("h3", {}, res.kind === "dose" ? "Effect and best dose at a cost" : "Effect and best threshold"), ...(res.kind === "dose" ? doseEffects(res, setup, q.goal || setup.goal) : []), ...answers(t, res, setup));
  if (!res.intervals && again) parts.push(el("p", {}, again));
  if (res.rules) { const r = res.rules[0], ci = res.intervals, cell = s => s.map(x => number(x, 4)).join(" and ");
    parts.push(el("details", {}, el("summary", {}, "All numbers"), el("div", {class: "wide"}, el("table", {class: "small"}, el("tr", {}, ["Cost", "Best threshold", "Four splits", ci ? "95% interval" : "", "At an end", "Treated", "Net gain"].filter(Boolean).map(h => el("th", {}, h))),
      r.best.map((b, i) => el("tr", {}, el("td", {}, number(k * res.costs[i])), el("td", {}, cell(b.theta)), el("td", {}, b.splits.map(cell).join("; ")), ci ? el("td", {}, `${cell(ci.low[i])} to ${cell(ci.high[i])}`) : null, el("td", {}, `${b.ends} of 4`), el("td", {}, percent(b.share)), el("td", {}, number(k * b.gain)))))))); }
  const code = t.code || {};
  parts.push(el("p", {class: "quiet fine"}, `Took ${sayTime(res.seconds.total)}. Code version ${code.commit || "unknown"}${(code.changed || []).length ? `, with changes not yet committed in ${code.changed.map(f => f.split("/").pop()).join(", ")}` : ""}.`));
  return parts;
}

// ---------------------------------------------------------------- the form

function tester(r) {
  const box = el("div", {class: "tester"}), {setups: known = [], why_not: why} = D.tests[r.id] || {};
  if (!known.length) { box.append(el("p", {}, why ? `This source can’t be tested with the files on this computer. ${why}` : r.disk.startsWith("archived") ? "The data were moved to Dropbox and are not on this computer. Ask Claude to fetch them and connect a test." :
    r.has_data ? "The data are on this computer, but this source is not connected to a test yet. Ask Claude to connect it." : "There are no data for this source on this computer, so it can’t be tested here.")); return box; }
  if (!served) { box.append(el("p", {}, "Open this page from the status page (http://127.0.0.1:8780/data) to run a test.")); return box; }
  const form = el("div", {class: "form"}), progress = el("div", {"aria-live": "polite"}), past = el("div", {}), shown = el("div", {class: "report"});
  let setup = known[0], read, timer, watching = null;
  const field = (name, node, hint) => el("label", {}, name, node, hint ? el("span", {class: "quiet fine"}, hint) : "");
  const input = (value, more = {}) => { const n = el("input", {type: "text", inputmode: "decimal", ...more}); n.value = value ?? ""; return n; };
  const value = n => n.value.trim().replace("−", "-").replace(/,(?=\d{3})/g, "");

  const guess = draws => { const s = setup.seconds; if (!s) return ""; return sayTime(s.total + (draws ? draws * (s.draw || s.fit) * 1.3 / s.workers + s.load : 0)); };
  function build() {
    const k = setup.binary ? 100 : 1, groups = setup.covariates.filter(c => !c.only_effect), pick = (chosen, list) => list.map(c => { const i = el("input", {type: "checkbox", value: c.name}); i.checked = chosen.includes(c.name); return [i, el("label", {class: "tick", title: c.name}, i, c.label)]; });
    const which = el("select", {onchange: ev => { setup = known.find(s => s.key === ev.target.value); build(); }}, known.map(s => el("option", {value: s.key}, s.label))); which.value = setup.key;
    const goal = el("select", {}, el("option", {value: "higher"}, "higher is better"), el("option", {value: "lower"}, "lower is better")); goal.value = setup.goal;
    const use = pick(groups.map(c => c.name), groups), vary = pick(setup.varies, setup.covariates), ranges = setup.ranges.map(g => [input(g.lo), input(g.hi)]), trim = input(setup.trim ? 100 * setup.trim : "");
    const model = el("select", {}, setup.models.map(m => el("option", {value: m}, m === "logit" ? "Logit (for a yes/no outcome)" : "Linear"))), low = input(""), high = input(""), band = input(""), seed = input(setup.seed), draws = input(200);
    const tally = el("span", {}), retally = () => { tally.textContent = `${use.filter(([i]) => i.checked).length} of ${use.length}`; };
    use.forEach(([i]) => i.addEventListener("change", () => { retally(); const v = vary.find(([x]) => x.value === i.value); if (v) { v[0].disabled = !i.checked; if (!i.checked) v[0].checked = false; } })); retally();
    const pair = (name, [a, b], hint) => el("fieldset", {}, el("legend", {}, name), el("div", {class: "pair"}, a, el("span", {}, "to"), b), hint ? el("span", {class: "quiet fine"}, hint) : "");
    a11y(ranges, setup.ranges); low.setAttribute("aria-label", "Lowest cost"); high.setAttribute("aria-label", "Highest cost");
    read = n => ({source: r.id, setup: setup.key, goal: goal.value, model: model.value, seed: value(seed), draws: n ? value(draws) : 0, band: setup.budget && value(band) !== "" ? String(Number(value(band)) / 100) : null, trim: setup.trim ? String(Number(value(trim)) / 100) : null, range: ranges.map(p => p.map(value)),
      covariates: use.filter(([i]) => i.checked).map(([i]) => i.value), ...(setup.varies.length ? {varies: vary.filter(([i]) => i.checked).map(([i]) => i.value)} : {}),
      cost_lo: value(low) === "" ? null : String(Number(value(low)) / k), cost_hi: value(high) === "" ? null : String(Number(value(high)) / k)});
    const quick = guess(0), slow = () => { const n = Number(value(draws)) || 0, t = guess(n); go2.textContent = `Run with intervals${t ? ` (about ${t})` : ""}`; };
    const go = el("button", {type: "button", onclick: () => send(0)}, `Run the test${quick ? ` (about ${quick})` : ""}`), go2 = el("button", {type: "button", class: "second", onclick: () => send(1)}); slow(); draws.addEventListener("input", slow);
    form.replaceChildren(el("div", {class: "two"}, field("Outcome", which), field(`“${upper(setup.outcome)}”`, goal)), setup.note ? el("p", {class: "quiet"}, setup.note) : "",
      el("div", {class: "two"}, setup.ranges.map((g, j) => pair(`Thresholds to try: ${g.label}`, ranges[j], `Now ${number(g.now, 5)}. The data run from ${number(g.min)} to ${number(g.max)}.`)),
        setup.trim ? field("Smallest chance of treatment allowed (%)", trim, "Units treated almost always or almost never are left out. A smaller number keeps more of the data.") : ""),
      el("details", {}, el("summary", {}, "Covariates used: ", tally), el("p", {class: "quiet fine"}, "They predict the score and the outcome. ",
        el("button", {type: "button", class: "plain", onclick: () => { use.forEach(([i]) => { if (!i.checked) { i.checked = true; i.dispatchEvent(new Event("change")); } }); }}, "Use all"), " ",
        el("button", {type: "button", class: "plain", onclick: () => { use.forEach(([i]) => { if (i.checked) { i.checked = false; i.dispatchEvent(new Event("change")); } }); }}, "Use none")), el("div", {class: "ticks"}, use.map(u => u[1])),
        setup.varies.length ? [el("p", {class: "quiet fine"}, "The effect may also change with:"), el("div", {class: "ticks"}, vary.map(u => u[1]))] : el("p", {class: "quiet fine"}, "The effect may change with every covariate used.")),
      el("details", {}, el("summary", {}, "More choices"), el("div", {class: "two"}, setup.models.length > 1 ? field("Outcome model", model) : "", pair(`Costs to cover${setup.binary ? " (percentage points)" : ""}`, [low, high], "Empty: chosen from the size of the effect."),
        setup.budget ? field("Largest change from today’s dose (%)", band, "For the best curve under today’s budget. Empty: any dose inside the data.") : "", field("Random split", seed, "Another number splits the data differently."), field("Resamples for the intervals", draws, "200 for a look; the paper uses 999."))),
      el("div", {class: "go"}, go, go2));
  }
  const a11y = (ranges, labels) => ranges.forEach((p, j) => p.forEach((n, i) => n.setAttribute("aria-label", `${i ? "Highest" : "Lowest"} threshold, ${labels[j].label}`)));

  const fail = text => progress.replaceChildren(el("p", {class: "wrong"}, text));
  const lock = on => form.querySelectorAll(".go button").forEach(b => { b.disabled = on; });
  async function send(withIntervals, request) {
    lock(true); progress.replaceChildren(el("p", {}, "Starting."));
    try { watch((await ask("/test", request || read(withIntervals))).run); } catch (e) { fail("Not started: " + e.message); lock(false); }
  }
  async function watch(run) {
    watching = run; lock(true); clearTimeout(timer);
    try {
      const t = await ask("/data/test?run=" + encodeURIComponent(run));
      if (watching !== run) return;
      if (t.state === "running") {
        const spent = Math.max(0, (Date.now() - new Date(t.started)) / 1000);
        progress.replaceChildren(el("p", {class: "busy"}, el("b", {}, t.step + "."), ` ${Math.floor(spent / 60)}:${String(Math.floor(spent % 60)).padStart(2, "0")} so far. `,
          el("button", {type: "button", class: "second", onclick: async () => { try { await ask("/test-stop", {run}); } catch (e) { fail(e.message); } }}, "Stop")));
        timer = setTimeout(() => watch(run), 1000); return;
      }
      lock(false); watching = null; list();
      if (t.state === "done") { progress.replaceChildren(); open(t); } else fail(t.state === "stopped" ? "Stopped. Nothing was estimated." : "The test failed: " + (t.error || "no reason given"));
    } catch (e) { watching = null; fail("Lost contact with the status page server: " + e.message); lock(false); }
  }
  function open(t) {
    const s = known.find(x => x.key === t.request.setup); if (!s) return;
    const n = 200, old = setup; setup = s; const time = guess(n); setup = old;
    const again = el("button", {type: "button", class: "second", onclick: () => { box.scrollIntoView({block: "start"}); send(1, {...t.request, draws: n}); }}, `Add 95% intervals${time ? ` (about ${time})` : ""}`);
    shown.replaceChildren(el("h3", {class: "big"}, `${s.label}, ${when(t.started)}`), ...report(t, s, again));
  }
  async function list(first) {
    try {
      const out = await ask("/data/tests?id=" + encodeURIComponent(r.id)), done = out.items.filter(i => i.state === "done");
      if (first && out.running && out.running.startsWith(r.id + "/")) watch(out.running);
      if (!done.length) { past.replaceChildren(); return; }
      const pick = el("select", {onchange: ev => load(ev.target.value)}, done.map(i => el("option", {value: i.run}, `${when(i.time)}, ${i.title}${i.intervals ? ", with intervals" : ""}`)));
      past.replaceChildren(field(`Saved tests (${done.length})`, pick));
      if (first && !shown.children.length) load(done[0].run);
    } catch (e) { past.replaceChildren(el("p", {class: "wrong"}, e.message)); }
  }
  async function load(run) { try { open(await ask("/data/test?run=" + encodeURIComponent(run))); } catch (e) { fail(e.message); } }
  box.show = run => { load(run); };
  build(); list(true);
  box.append(form, progress, past, shown);
  return box;
}

// ---------------------------------------------------------------- everything tried

const KINDS = {test: "Tests from this page", decision: "Your decisions", corrected: "Corrections", result: "Results", log: "Log entries", run: "Saved runs", note: "Notes", script: "Scripts"};
const ONE = {test: "Test", decision: "Your decision", corrected: "Correction", result: "Result", log: "Log entry", run: "Saved run", note: "Note", script: "Script"};

function past(r, openTest) {
  const box = el("div", {}, el("p", {class: "quiet"}, "Reading the log, the notes and the saved runs."));
  if (!served) { box.replaceChildren(el("p", {}, "Open this page from the status page (http://127.0.0.1:8780/data) to see this.")); return box; }
  ask("/data/history?id=" + encodeURIComponent(r.id)).then(({items}) => {
    const off = new Set(), tally = {}, rows = el("div", {class: "tried"}); let limit = 40;
    items.forEach(i => tally[i.kind] = (tally[i.kind] || 0) + 1);
    const draw = () => {
      const hit = items.filter(i => !off.size || off.has(i.kind));
      rows.replaceChildren(...hit.slice(0, limit).map((i, n) => entry(i, n && hit[n - 1].date === i.date)), hit.length > limit ? el("button", {type: "button", class: "second", onclick: () => { limit = 1e9; draw(); }}, `Show all ${hit.length}`) : "");
    };
    const entry = (i, same) => el("div", {class: "entry"}, el("div", {class: "date fine"}, same ? "" : i.date || "No date"), el("div", {},
      el("div", {}, el("span", {class: "kind"}, ONE[i.kind]), i.title ? el("b", {}, i.title) : "", i.state && i.state !== "done" ? el("span", {class: "quiet"}, ` (${i.state})`) : ""),
      (i.text || []).map(t => el("p", {}, t)), i.extra ? el("p", {class: "quiet fine"}, i.extra) : "",
      i.quote ? el("details", {}, el("summary", {}, "Source"), el("blockquote", {}, i.quote), el("div", {class: "fine quiet"}, i.where)) : "",
      i.full ? el("details", {}, el("summary", {}, "Read the entry"), el("pre", {}, i.full)) : "",
      i.kind === "test" && i.state === "done" ? el("button", {type: "button", class: "plain", onclick: () => openTest(i.run)}, "Open the result") : "", files(i)));
    const files = i => { const links = (i.links || []).map(f => el("a", {href: "/data/file?path=" + encodeURIComponent(f.path), target: "_blank", rel: "noopener"}, f.label)), rest = i.more ? [el("span", {class: "quiet"}, `and ${i.more} more files in the same place`)] : [];
      return !links.length ? "" : links.length <= 3 ? el("div", {class: "files fine"}, links, rest) : el("details", {}, el("summary", {}, plural(links.length, "file")), el("div", {class: "files fine"}, links, rest)); };
    box.replaceChildren(el("p", {class: "quiet"}, `${plural(items.length, "item")}, newest first. This is everything written down or saved, including what failed or was replaced. Runs that were never saved can’t be shown.`),
      el("div", {class: "chips"}, Object.keys(KINDS).filter(k => tally[k]).map(k => el("button", {class: "chip", type: "button", "aria-pressed": "false", onclick: ev => { off.has(k) ? off.delete(k) : off.add(k); ev.currentTarget.setAttribute("aria-pressed", String(off.has(k))); draw(); }}, `${KINDS[k]} ${tally[k]}`))), rows);
    draw();
  }).catch(e => box.replaceChildren(el("p", {class: "wrong"}, "Could not read the history: " + e.message)));
  return box;
}

// ---------------------------------------------------------------- the three views of a data set

function views(r, summary, start) {
  const parts = {summary: ["Summary", () => summary], test: ["Test it", () => tester(r)], tried: ["Everything tried", () => past(r, run => { show("test"); made.test.show(run); })]}, made = {}, holder = el("div", {});
  const tabs = Object.entries(parts).map(([key, [name]]) => el("button", {type: "button", role: "tab", "data-view": key, onclick: () => show(key)}, name));
  function show(key) {
    tabs.forEach(t => t.setAttribute("aria-selected", String(t.dataset.view === key)));
    if (key === "tried" && made.tried) delete made.tried;                                  // read again: a test may have been added
    made[key] = made[key] || parts[key][1](); holder.replaceChildren(made[key]);
    if (served) history.replaceState(null, "", "#" + r.id + (key === "summary" ? "" : "/" + key));
  }
  const box = el("div", {class: "views"}, el("div", {class: "tabs", role: "tablist"}, tabs), holder);
  show(parts[start] ? start : "summary");
  return box;
}
