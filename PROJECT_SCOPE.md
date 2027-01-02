# PerfRDD project scope

The current agreed scope and methodology of the paper, in one place. Start every new
session by reading this file, then the newest entries in `RESEARCH_LOG.md` and
`../manuscript/TODO.md`.

- **Last reviewed with the author:** 2027-01-01, a full refresh pass (Claude; started 2026-12-28)
- **Covers decisions up to:** research log entry of 2027-01-01 ("Paper: the estimator is written as Algorithm 1 in Section 3.4")

This file holds author decisions only. Evidence and derivations stay in `RESEARCH_LOG.md`;
tasks stay in `../manuscript/TODO.md`. Every item below can be traced through the
decision history at the end. How to change this file is described in "Updating this file".

## Goal

- **Deliverable:** a journal submission, formatted for *JRSS-B* (Journal of the Royal
  Statistical Society, Series B) since 2026-11-23; the venue is the goal for now, not
  final, and there is no date. (Before 2026-11-23: *Biometrika* style; last
  Biometrika-format version manuscript 03b749e.)
- **Paper of record:** `../manuscript/differing_slopes.tex`, the main paper (article class,
  12 pt, A4, double-spaced); Appendices 1-7 are the Supplementary Material,
  `../manuscript/differing_slopes_supplement.tex`: 1 conventions and guide, 2 proof of
  Theorem 1, 3 identification, 4 consistency and lemmas, 5 extensions of the theory,
  6 taxi application, 7 simulations (since 2027-01-01). Shared preamble `ds_preamble.tex`;
  `latexmkrc` builds each document's cross-references to the other. The main text
  carries the argument; complete proofs go in the supplement. JRSS-B asks for under 30
  pages in its format (the main paper with references is 34 since the Section 2.4 cut
  of 2026-12-14, manuscript 4597eae; 35 after the three figures of 2026-12-05 and
  2026-12-06, 33 before; author: no targeted trim, cuts only where they help the
  reading, confirmed 2026-12-02, 2026-12-08, at 34 pages on 2026-12-15 and at 36 pages on
  2026-12-28: no page target, the author decides mark by mark; 35 pages on 2027-01-01), an abstract of at most
  200 words without citations, and five or six key words in alphabetical order (five
  since 2026-11-23: "Semiparametric estimation" added). An RSS-template preview,
  `differing_slopes_rss.tex`, reads the same text (author's request, 2026-11-30); the
  submission files are unchanged by it.
- **Frozen:** `prelim/prelim.tex` and `prelim/slides.tex` are the prelim record. Do not edit
  them unless the author asks.
- **Name:** "Performative RDD" is a legacy name. The paper does not model units reacting to
  the cutoff.
- **Main contribution** (2026-10-20): the cutoff itself as the estimand leads. The paper
  point-identifies the utility-maximizing cutoff from data under one deterministic cutoff
  and gives a root-n limit for it. Two things support that headline:
  - an effect that varies with the covariates as well as the latent type, so the utility
    follows the covariate composition of each counterfactual margin (2026-10-21: no
    longer described as a "correction");
  - the limit theory for trimming with a generated regressor.
- **Abstract** (the author's Overleaf rewrite of 2026-11-19; confirmed 2026-12-02,
  "Scope follows my abstract"): the threshold rule, the question whether the threshold
  in use is the best one, the score residual to "tackle endogeneity" (kept, 2026-11-30),
  the conditional treatment effect and the threshold, root-n, and the taxi. It no
  longer states the novelty claim, and neither does §1 since 2026-12-21. (Before: the 2026-11-04 abstract
  folded the novelty claim into its root-n sentence.)

## Model and target

- **Score:** Q = gamma' X~ + eta, a linear index plus a latent residual. X is independent of
  eta (kept after the reviewer report of 2026-11-23; author, 2026-11-30: "We are not
  relaxing the independence").
- **Effect:** given (X, eta), W has mean alpha(eta) + X' beta2. X is centered, so
  alpha(eta) = E(W | eta), the average effect at latent type eta. Differing slopes is the
  model and common slope is a special case. The effect is linear in X.
- **Positioning in the text** (2026-10-21): the paper presents differing slopes as its
  setting, not as an extension of a common-slope model. Common slope appears only as
  the beta2 = 0 special case (Corollary "Common slope" and the sentence in §2.4 that
  points to it). The outcome model is written without potential outcomes:
  Y = b(eta) + X' beta1 + D W + eps.
- **Notation:** alpha, not a, is the treatment-effect function, in the paper and the
  notebook.
- **Section titles** (author, 2026-12-26): Section 5 is "Simulation studies" and Section 6
  "Real data analysis".
- **Paper notation** (2026-10-21): the assumptions are (A1)-(A7) since 2026-12-23
  (author: "I still like the (Ax) simplification, can we revert to that?"): (A1) single crossing (Section 2.4, restated in 4.1 since 2026-12-27; keep the wordings the same),
  (A2) fitting intervals and overlap, (A3) moments, (A4) smoothness, (A5) a continuous covariate, (A6) spline
  bases, (A7) fold partition; (A5') in Appendix 2 is the weaker form of (A5). On 2026-12-22 the single crossing was
  "Assumption 1" and the others (A1)-(A6); for part of 2026-12-23 all were "Assumption 1-7", with the numbers of today.
  Older entries use the labels of their date ((A1)-(A7) in another order before 2026-12-22, (DS1)-(DS7) before that);
  the conditions of Proposition C1 (unique interior optimum, general form; Proposition 2
  until 2026-11-11) are (U1)-(U4); symbols carry
  no "DS" tag (R_Y, r_out, xi, F*_eps, sigma^2, ...); the negative utility derivative
  -U_eps'(phi) is Upsilon(phi), so that Z stays free for score covariates. eta is called the
  "latent ability", not "latent type", and "the residual" (not "latent residual")
  where the score decomposition or its estimate is meant. The notebook
  and the log keep the old labels as a record. Since 2026-11-04 (author, "Yes, all"):
  §3's regressor is \hat z_i as in the appendices; density sieve Pi_L, calG_L, breve N_L;
  bias constant calB; sample size n throughout; \hat I_i defined in §3. One name each:
  "outcome interval J", "trim window [l_0,u_0]", "trim endpoints", "supported
  population", "folds". Applied once the taxi theory landed (manuscript 558099d): no eps
  subscript on representers and loadings (r_out, r_T, L_T, A_U, A_T, F*, s*, ...), Gram
  matrix Sigma_K, B of Lemma ds-rout = ell_2, Block D's G_a(q) (G_gamma = G), quantile
  influence zeta_p, f_T -> g, bare S. "Threshold", never "cutoff" (author, 2026-11-04).
  Renames of 2026-11-18 (review-6 m20, author marked "x", manuscript 5a071bc): quantiles
  q_p and \hat q_p (not Q_p); the fold index q is gone (the four roles are written out);
  boundary masses B_l, B_u, B_v (not b_l, b_u, b_v); the
  regression function m (not m_0) and the knot-rule count n_min; zeta_gamma (not
  varphi_gamma). Known clash the author accepted: B_l, B_u, B_v beside B(Z), c_B and
  calB. s* became F' (review-6 m35, 2026-11-19). The grid maximizer and its mesh (h_n, briefly Delta_n) are
  gone: the paper allows any point within o_p(n^{-1/2}) of the maximizer (author,
  2026-11-18: "can we leave that part vague about the actual maximizer choice?";
  manuscript eee4608), and §3.4 says in one sentence how the numbers are computed.
  Numbering and statements of 2026-11-19 (review-6 round 2, manuscript e862b51):
  identification is Proposition 1 (prop:ds-ident), so the threshold-derivative
  representation is Proposition 2 (Lemma C1 since 2026-12-21, so Lemmas C1-C2 became C2-C3)
  and consistency Proposition 3; the representation needs only E(|W| I_0) < infinity;
  (A1) (then (A1)(iii)) keeps one interior zero of tau_eps with tau_eps' > 0 there (its regularity clauses, given by Lemma C2, are gone); Lemmas D3 and E3 no longer
  assume a Lipschitz constant for \hat F. "Small-sample design" replaces "nonlinear
  design" for the second small-sample design of §5.4.
  (A2)(ii) since 2026-12-16 (manuscript ef799d6): overlap at every e in J, and only M_0 at
  the lower end and M_1 at the upper end of J nonsingular (was: both matrices at every e
  in J). Proposition 1 is stated on the trim window since 2026-12-21 (manuscript ef5309c):
  eta has a positive density on [l_0, u_0], and M_0(l_0) and M_1(u_0) are nonsingular. A
  note after it says any interval meeting these two conditions can replace the window;
  Appendix 3 proves that version.
  (A1) (Single crossing, `ass:ds-crossing`) is in Section 2.4 since
  2026-12-22 (manuscript f286b40), content unchanged. (A2) keeps (i) the fitting intervals
  and (ii) overlap and the two matrices on J. M_0(e) and M_1(e) are defined in Section 2.3,
  and the main results assume (A1)-(A7).
  (A5) since 2026-12-22 (manuscript 8385572): one coordinate of X has a nonzero coefficient
  in T and, given the others, a bounded C^1 density with a bounded derivative; the other
  covariates can be discrete. The former smoothness condition is (A5') in Appendix 2, which
  is all the proofs use. The taxi result assumes (A5'), since distance enters the score twice.
  The quantile assumption, called (A6) until 2026-12-22, is dropped (manuscript d683afd): the
  candidate set Phi must contain the deployed threshold phi_0 (Section 2.2), so both trim
  quantiles lie in V_Phi, where (A4) gives g > 0. It is now part (iii) of (A5'), and Lemma D8
  derives it.
- **Target:** the hard-trimmed utility maximizer phi*_eps. The trim level eps is fixed and
  chosen by the user. Present phi*_eps as the optimal cutoff for the population the data
  supports. Add a remark relating it to phi*, and show sensitivity to eps in the
  application (taxi, author, 2026-12-22: the supplement's robustness table also gets
  rows at eps = 0.125 and 0.15, with the share of rides in the window and bootstrap
  intervals, the run priced first; 0.20, with 2% of rides, is not added; run on 2027-01-01,
  not yet in the paper: $12.31 [$11.79, $12.76] with 16% of rides and $11.78 [$11.02, $12.41]
  with 8%, so the second interval does not contain $12.87). Where the eps endpoints fall outside the data, the window is the eps
  window capped at fixed residual quantiles (taxi: the central 99%), and the theory
  covers that cap (2026-11-04). Confirmed 2026-11-04 against two alternatives, a window
  fixed before the analysis and a window at fixed residual shares (a trimmed mean in
  eta-hat, which would drop the trim-quantile condition and Block D): the eps window stays because it assures
  the propensity floor on the target's population by definition.
- **Interior optimum:** state a proposition with simple sufficient conditions, as a
  single-crossing condition on alpha(eta) - c + beta2' E(X | T = phi - eta) over the trim
  window. It extends "Uniqueness of the maximizer" in `../manuscript/goodstuff.tex`.
  Done (2026-10-19): Proposition 2 of the paper, with the single crossing, now
  (A1), as the condition.
  Rewritten (2026-11-04): uniqueness is argued by "the margin moves up" (log-concave g
  moves the marginal units' latent ability up, log-concave f_eta on the window moves
  their index up; a local form of Efron 1965), with the three-term decomposition kept
  in Appendix 3 for the curvature. (U1) asks for log-concave f_eta only when lambda is
  not constant on V_Phi.
  In the main text again (2026-12-21, manuscript a164396): Proposition 2 is a short special
  case of Proposition C1 (g strictly and f_eta weakly log-concave; alpha and lambda
  nondecreasing, one strictly increasing; tau_eps negative at phi_L and positive at phi_U).
  The text says the conditions are stronger than needed, and Appendix 3 collects the weaker
  ones (the author replaced Remark 2 by that sentence, 2026-12-22, manuscript f41ed63). The
  theory still assumes only the single crossing, now (A1) in Section 2.4, before
  Proposition 2 (2026-12-22, formerly (A1)(iii)).
  In Appendix 3 again (2026-12-29, manuscript 342f535, author's "Do this" note): the special
  case is Proposition C2 there, word for word, after the general form C1; Section 2.4 keeps the
  definition of V_Phi and one paragraph on the three conditions. Numbers since then: consistency
  is Proposition 2 (was 3), opposing heterogeneity C3 (was C2), trimmed against untrimmed C4
  (was C3). The two corollaries of Section 4.2 are one, Corollary 1 (role rotation,
  `cor:ds-rotation`): (i) uncorrelated role influence functions, (ii) the rotated average and
  the pooled maximizer. Label `cor:ds-uncorrelated` no longer exists.

## Estimator

- **Split:** four roles with one shared first stage: first stage, outcome, index (density
  and trim endpoints), and evaluation.
- **Fixed and rotated:** the paper states a theorem for one fixed assignment and a
  corollary for the rotated estimator. The rotated estimator is the average of the four
  per-rotation thresholds. The paper keeps the average and adds a remark on its
  second-order bias, with the pooled and combined alternatives (2026-10-19).
- **Nuisances:**
  - one spline series projection of h = (g, rho_X) on one full clamped basis (2026-10-20;
    the pairwise empirical-tail route is not used);
  - a stacked spline outcome regression (equivalently, one partially linear fit per arm);
  - an ordinary-least-squares first stage.
- **Spline sizes** (2026-10-20): a fixed deterministic rule inside the range of (A6) (the
  n^{11/60} rule of the simulations). Cross-validation over a grid inside that range is a
  robustness check only.
- **Full-sample reuse:** a §5.2 paragraph and simulations (within 0.03 of the rotated
  average's mean in every setting of the Appendix 7 dependence path), with no theory
  (author, 2026-11-19: "mention what happens to full sample reuse somewhere in the main
  paper"; confirmed 2026-12-02).
- **No efficiency or debiasing in the paper** (2026-10-19): the paper keeps the plug-in
  estimator with the OLS first stage and makes no efficiency claim. The debiased
  evaluation score and the efficient first stage stay in the notebook as a record.

## Theory

- **Rigor:** the theory must be complete. Uniform consistency of U-hat and
  its first two derivatives, once assumed, is derived from primitive assumptions, not assumed.
  Done (2026-10-19): Proposition 3 of the paper; in the paper (A6) names the
  sieve and rate condition. Since 2026-12-18 (manuscript a803e9b; confirmed 2026-12-22)
  Proposition 3 states convergence of the first two derivatives only, not of the level:
  U-hat targets U_eps minus a constant that does not depend on phi, and consistency of
  the maximizer follows from the derivative on the interval Phi. The truncated utility
  U^T is defined in the proof, not in Section 3.3.
- **Asymptotics:** pointwise, for a fixed data-generating process and a fixed eps.
- **Proof route** (2026-10-20): the first-stage effects are found by conditioning on the
  first-stage fold, under the index-family condition ((A5') in Appendix 2); X is centred without loss of
  generality (exact shift invariance); fourth moments of X~; spline sizes
  n^{1/7} << K << n^{1/4} and n^{1/8} << L << n^{1/4}. The old Taylor-expansion route is
  kept only in a draft-only note in the paper.
- **Boundary optima** (always treat or never treat) are outside the CLT.
- **Taxi extension** (2026-11-04): the supplement extends Theorem 1 to the §6 use
  cases, with each step reviewed before it goes in, and the hedge in §6 becomes a
  pointer to it. Three gaps: the effect uses a subset of the score covariates (a
  restricted D·X block, with its rank condition); a covariate enters the score through
  several columns, as a smooth increasing function (extends (Q1m)); and the window is
  capped at residual quantiles (endpoint terms a trimmed mean in eta-hat). Plan agreed
  (2026-11-04): notebook derivation with numerical checks, proof review, then the
  appendix.
- **Outcome region J in §6** (2026-11-04): J is chosen once from the full-sample
  residuals and held fixed in every fit and bootstrap draw; §6 says so in one sentence,
  and the theory treats J as given. No proof for an estimated J.

## Inference

- Bootstrap confidence intervals, supported by coverage simulations. The paper has no
  bootstrap validity theorem.
- **Bootstrap proof, in progress outside the paper** (author, 2026-12-02: "keep the
  bootstrap validity theorem as an in-progress item outside of the appendix, only to be
  brought up later, such as during review"). The proof written on 2026-11-30 (Theorem H1:
  given the data, the re-split bootstrap of the rotated average has the limit of
  Theorem 1, so the percentile interval is asymptotically exact; not the taxi estimator
  or day resampling) moves from the supplement's Appendix 8 to a standalone note,
  `../manuscript/bootstrap_validity.tex`. The supplement goes back to Appendices 1-7 and
  the main text to its wording before 2026-11-30 (supported by simulation, not proved),
  keeping the 2026-11-29 summary of the coverage evidence. The reviewers' minor fixes and
  the check of the external theorem numbers wait in the note.
- The paper reports percentile intervals, with 999 draws in the coverage simulations
  (2026-10-20).
- **Section 4.2** (4.3 before 2026-12-25; author, 2026-12-22): the paper keeps "We do not prove the validity of
  this bootstrap here" and gives no reason. The reason it gave (re-splitting departs from
  the fixed folds of (A7)) contradicts the draft proof and is dropped.
- The analytic four-role variance is used only as a cross-check in simulations.

## Simulations

- **Comparisons:** our estimator against the truth, plus an oracle with known nuisances.
  Nothing else. The linear-in-eta negative control in the paper's §5.3 table is dropped
  (2026-10-20).
- **Gaps closed** (2026-10-19 and 2026-10-20): the four-role run with the spline outcome
  fit; the displayed design at its own optimum; bootstrap coverage for
  the rotated estimator; the nonlinear alpha, b design.
- **Displayed design** (2026-11-12): nonlinear alpha and b,
  alpha(eta) = 2 + 0.4 eta + 0.8 tanh(1.5 eta), b(eta) = eta^2/2 + 0.3 sin(2 eta), the rest
  as before; target phi*_eps = 0.468829 (0.545103 with the old linear alpha). The
  second (quadratic) design stays as the small-sample check. The bootstrap coverage
  table (Table 2) and the non-Gaussian check of Appendix 7 were rerun in this design on
  the Great Lakes cluster (2026-11-15, manuscript d733c15); every §5 table now uses it.
- **Coverage runs to add** (2026-11-16): Table 2 at n = 64,000 grows from 200 to 500
  data sets (done 2026-11-16, manuscript aa8cd7e); 999-draw bootstrap coverage for the
  t5 and mixture designs (done 2026-11-17, manuscript c1593c0: Appendix 7 table
  `tab:ds-ng-coverage`). The quadratic small-sample design already has its coverage table
  (`tab:ds-nonlinear-bootstrap`, 500 data sets per n, 999 draws), so it gets no new run.
- **Designs like the application** (author, 2026-11-17: "do more sims that match this
  1) unbalanced treatment setting and 2) different first stage R^2 from 0.1 to 0.9", then
  free rein overnight for runs and ablations that make the paper better): ten designs
  built from the Section 5 design (R^2 0.1-0.9; half or 11% of units treated), plus a
  taxi-like design (R^2 0.925, 11% treated, eps 0.05, up to n = 633,616), with the taxi
  window cap; 500 data sets x 999 draws per cell. In the paper as §5.5 and an Appendix 7
  part (manuscript 0aeca55). The taxi application also reports a bootstrap that resamples
  days and day-hours (manuscript 19365d7).
- **Departures suggested by predicted referee concerns** (author, 2026-11-18: "do all
  five", after "its better if the simulations are not from taxi"): synthetic designs
  that change one feature of the Section 5 or Appendix 7 design (31 groups with unit and
  group bootstraps, an effect term outside the model, a score on a grid, flat
  utilities, a skewed residual, X-eta dependence at taxi strength), 500 data sets x 999
  draws at n = 16k-256k; Appendix 6 rerun on the four-role estimator. In the paper as
  §5.6 and Appendix 7 parts (manuscript 1aabdca; the Appendix 6 run is Appendix 7.1 since
  2027-01-01). The taxi-based (plasmode)
  simulation was dropped at the author's request.
- **Differing-slopes simulation (Appendix 7.1, Appendix 6 until 2027-01-01)** (author,
  2026-12-28): rerun with the narrower set of candidate thresholds Phi = [-1.5, 1.5], so
  that (A2)(i) holds (with Phi = [-3, 3] it did not, and the paper says so). Run on
  2027-01-01; the paper still shows the [-3, 3] numbers until the author says to replace them.

## Application

- NYC taxi tip menus only. The purpose is to show the method working, with an estimate and a
  bootstrap CI, not to make a policy claim. More datasets may be added later if needed.
- **Sample:** January 2009 VTS credit-card rides with the Haggag–Paci restrictions except
  their $5–$25 fare range, which selects on the running variable. The restricted sample is
  kept for a comparison subsection.
- **Taxi model:** the treatment effect is nonlinear in eta and linear in the covariates (no
  functions of distance in the D*X block), and eta should carry meaning.
- **Taxi specification** (2026-10-27; final since 2026-11-16): the paper's use case is
  R2-E1. The fare
  is on the square-root scale (the paper writes Q = sqrt(fare), 2026-11-12; the code uses
  Box-Cox 1/2), the sample is the daytime rides with every fare (2026-11-12: kept after an
  all-hours trial), the score has distance and log distance plus
  the indicators, and the effect is linear in distance. It replaces the 2026-10-20 plan to
  report S1-E1 and S2-E1 (dollar scale) side by side. The theory for it is the taxi
  extension under "Theory". Framing (2026-11-19, review-6 M1, author: "M1 you fix"): the
  application is a demonstration whose answer is a range. $12.87 in the main
  specification (cell $12.90); every row of the robustness table below $15; $11.76 to
  $13.15 across the rows where the effect varies with distance, $12.42 to $13.15 with the
  square-root fare; the gain is under one cent per ride in the main specification only.
  No ridge penalty is used for any reported number (stated in §6.3).
  The row with the effect also linear in log distance ($13.30, added 2026-11-19, which
  had widened the paper's range to $13.30) is dropped; the effect stays linear in
  distance, and Appendix 6 keeps one validation sentence that an effect also linear in
  log distance fits no better (author, 2026-12-02: "Keep the linear distance one").
  **Headline interval** (author, 2026-12-02): resampling rides, $12.87 [$12.56, $13.18];
  resampling days ([$12.42, $13.28]) and day-hours stay robustness rows.
- **Spline score R3-E1** (2026-11-04, revised the same day): a robustness row, not a
  second use case; R2-E1 stays the single use case. R3-E1 keeps the square-root fare and
  the effect linear in distance, with a spline in log distance plus the indicators in
  the score. Its row carries the identification caveat: D×distance keeps 0.48% of its
  variance after partialling.
- **§6 comparisons** (2026-11-04): the dollar-scale S1-E1 and S2-E1, the common slope and
  the $5–$25 sample are robustness rows; CMT is an external benchmark only.
- **Location-scale first stage** (2026-10-22): a robustness check for the taxi
  application only (notebook §8). The model keeps X independent of eta; the paper's
  theory is not extended to the location-scale model. A comparison row that combines
  the spline score (R3-E1) with the location-scale fit is added (author, 2026-12-02,
  answering the open question on the taxi score and X-eta dependence), run on Great
  Lakes with the cost stated first. Result: $12.75 [$12.21, $13.14] (2026-12-03). The
  paper reports $12.87 under the model, and $12.45 to $12.75 if the effect depends on
  the residual relative to its spread (author, 2026-12-03: "Apply all three").

## Positioning

- **Mukherjee, Banerjee & Ritov (Bernoulli 2026):** the paper builds on it, with the same
  Q decomposition and the same ideas. The target is larger (the threshold, plus differing
  slopes) and needs more machinery.
- **Wibisono et al. (2025):**
  - What they allow: a nonparametric alpha0(X, eta), without assuming X is independent of
    eta.
  - What they target: the ATT at the fixed cutoff.
  - Our position: our setting is harder, because counterfactual cutoffs need X independent
    of eta and an effect linear in X.
  - Do not discuss their differencing estimator.
- **Root-n rate:** no remark explaining it relative to threshold-learning papers.
- **Closest prior work (decided 2026-10-20; the paper's §1 follows this):**
  - Zhang, Ben-Michael & Imai, and Ben-Michael et al. (JASA 2025): they bound the
    unidentified counterfactual and give safety and regret guarantees. Our score model
    buys point identification and a root-n limit, at the price of three assumptions,
    named in §1 since 2026-11-18 (review-6 m5): X independent of eta, an outcome model
    linear in X, and stability of that model across thresholds.
  - Eckles et al. (Biometrika 2025): the identifying idea is framed through them. The
    covariate index randomizes treatment given eta, and it is observed and may enter
    outcomes.
  - Carneiro, Heckman & Vytlacil (2010): the first-order condition is a
    marginal-effect-equals-cost condition in their sense.
  - Crippa: not cited.
  - Novelty claim (out of the paper's text since 2026-12-21; author, 2026-12-25: "Keep it
    out"; kept here as background): no existing method point-identifies the utility-maximizing cutoff from
    one deterministic cutoff and gives a root-n limit for it.

  Reading brief: https://claude.ai/code/artifact/ba824b8e-f3cc-4d05-8c5b-0112bc3e5706.
- **Revised 2026-11-12 (author: "Fix all prior work"; manuscript e6da428).** §1 now:
  - credits Marinescu et al. (2022) for the same objective, the zero-local-effect
    condition, and an optimal threshold from one cutoff with bootstrap SEs, on the same
    January 2009 taxi rides (\$11.11; compared with \$12.87 in §6.4);
  - states the policy-learning contrast as "needs overlap" (the score is observed);
  - says Wibisono et al. have a nonparametric effect at the deployed threshold, without
    X ⊥ eta;
  - adds Rokkanen (2015), Yata (2021) and Bertanha (2020);
  - worded the novelty claim "under a score model" (the author removed the sentence on
    2026-12-21, manuscript f8f9828; it stays out).

  §1 order before the author's rewrite of 2026-12-21 (revised 2026-11-18, review-6 m4; author: "x, but also make the edit"):
  target and question; difficulty (no overlap, regression discontinuity is local); score
  models, which do not choose a threshold; prior work grouped by what it gives up, then
  work that extrapolates without optimizing; one paragraph with the gap sentence, the
  idea, the Eckles et al. comparison, the price and the supported population;
  contributions (no pointers, author 2026-11-18); taxi. The "purpose" sentence is gone.
  Since 2026-12-25 (manuscript 9a92797) a paragraph after the prior work gives the contrast
  (the best threshold identified, not bounded) and its price (the three assumptions above),
  and a paragraph before the contributions explains the supported population (b079a6a).

## Out of scope (future work)

Discrete Q, online or adaptive thresholds, multiple scores, the Chile grade-retention
application, and other candidate datasets. Nonparametric first stage or outcome in X.

A remark in Section 7 on the convergence rate without independence of X and eta is left
out unless a referee asks for it (author, 2027-01-01: "Not an important part unless a
referee asks for it"). The evidence is kept: `experiments/scripts/ds_rate_no_independence.py`
and the log entry "Rate of the threshold estimate when the spread of eta depends on X: the
rerun" (RMSE falling like n^(-0.34) without a model for eta given X, like n^(-0.52) with a
location-scale model).

## Side tracks (next paper)

Groundwork for a later paper, outside this paper's scope (2026-11-04). Agents work on it
only when the author asks; it does not change the sections above.
- **Two scores:** the two-score estimator and its datasets
  (`experiments/datasets/MULTI_RULE_DATASETS_20261027.md`). Binary outcomes are allowed
  (author, 2026-12-15), with a logit in each arm (`two_score.py`, `link="logit"`); this
  replaces "continuous outcomes only" (2026-10-28). Chile same-year enrollment, fitted
  on scores near the line (400-510), is the leading candidate for an example and is not
  chosen; the search continues (author, 2026-12-22).
- **Dose schedules:** the continuous-dose estimator on real data
  (`experiments/datasets/DOSE_SCHEDULE_DATASETS_20261028.md`). Candidate settings are
  ranked by interpretability: the dose a real lever, eta nameable, a natural X preferred
  to a higher R^2 (author, 2026-11-12). Binary outcomes are allowed (author, 2026-12-05),
  using the GLM note's logit machinery; before that only continuous outcomes were
  considered (2026-11-02). Chile SEP is on hold. The
  CWBH data asks users to contact its maintainers for a formal agreement, which needs
  an author decision before any publication. No setting is chosen yet: after the
  placebo runs of 2026-12-07 (UI on Washington wage records passes for employment and
  for earnings relative to the score; Medicare DSH passes only for removing the dose;
  taxi passes at the $15 jump; LCFF fails; SNF VBP, Canada Child Benefit, CHIP, ACA and
  MIPS are null or not credible) the author chose to keep searching for data before
  choosing (2026-12-08). The UI no-budget number in `dose_schedule_applications.tex`
  (3.0 weeks at 70% of the rate over all claimants; 2.15 over the 90% whose new benefit
  is supported) is left as it is for now (author, 2026-12-08). **Placebo tests**
  (author, 2026-12-08: "Report only"): a placebo result is reported beside a setting's
  estimate and does not by itself rule the setting out. The words "fails" and "not
  credible" in the log entries and READMEs of 2026-12-06 and 2026-12-07 are the agent's
  reading of the numbers, not a screen.
- **Binary outcomes** (2026-11-11): a generalized linear outcome model for a binary Y.
  Everything is in `../manuscript/binary_outcome_vlbw.tex`, the GLM note (see 2026-11-18 below); the separable expansion
  of the link keeps the paper's one-projection density block. Results so far
  (`experiments/datasets/BINARY_OUTCOME_ROUTES_20261110.md`): no outcome model gives an
  interior optimum on GPA or Chile; very low birth weight (`experiments/datasets/vlbw/`,
  NCHS 1995-2002 cohorts, 1500 g, infant survival) gives one under the logit once a per-infant
  cost is set (refitted without the ridge penalty, 2026-11-19: pooled 1995-2002, n = 2.1M,
  1546 g at c = 0.03, bootstrap [1502, 1578] g; 2002 alone 1445 g, [1252, 1508] g; smaller
  costs give the top edge of 1200-1800 g. The earlier optima at c = 0 to 0.02 came from the
  penalized fit. The local jump in 1995-2002 mostly goes away without the births recorded
  at exactly 1500 g; it is clear in 1985-1991, log 2026-11-12. Finding of 2026-12-16: the
  1546 g optimum needs constant covariate slopes, which the births reject; with the slopes
  free it is 1290 g or the 1200 g edge. Second finding of 2026-12-16: at false lines, where no treatment
  changes, the same model reports up to 4.4 points against 3.0 at 1500 g; for Chile same-year enrollment, a logit
  fitted only on scores of 400-510 is within about 1 point of zero at false lines and gives an interior line,
  464 at c = 0.10, `experiments/datasets/FALSE_LINE_TEST_20261216.md`; finding of 2026-12-17: the same near-the-line fit for the Wikipedia flags gets the effect at the line right, 1.6 points, but is off by up to 1.5 to 6.4 points 0.07 away, so still no best line, `experiments/datasets/wiki_ores/README.md`). The write-up of this setting with its method is
  `../manuscript/binary_outcome_vlbw.tex` (2026-11-11). Decision 2026-11-12: the method is the
  logit on both arms (spline tails or empirical tails, the latter the default); the linear probability
  model is kept only as the contrast and the additive-effect route is dropped. Decision 2026-11-19: W stays the difference of survival
  probabilities, F(a1) - F(a0); the log-odds target is set aside for now, and the author's next
  focus is estimating the nonparametric components (b and alpha). Decision 2026-11-18: the GLM note is the
  only binary-outcome document. It proves identification and consistency, gives the root-n limit
  through a general strategy with a simulation check, and holds the split bound, the exact-split
  theorem and the single-crossing conditions (which fail on the VLBW data); other links are in its
  Appendix B. The earlier sketch, `binary_outcome_sketch.tex`, was folded in and deleted (last version
  manuscript d0d9f22). The linear probability model fails on the VLBW data. The Chile 485 loan line (PAES scale) does not bind and is out. Next: more data sets with a binary outcome, selected for a
  treatment that is meaningful (a threshold someone chooses, a documented effect, a
  plausible cost, an effect that can cross the cost inside the score range); candidate
  lists go in `experiments/datasets/BINARY_OUTCOME_DATASETS_<date>.md`, and the author
  picks before anything is built. **False lines** (author, 2026-12-22): where a data set
  allows it, the estimator is also run at lines where no treatment changes, as a check
  beside the estimate. **Worked example of the GLM note** (author, 2026-12-22: wait for
  more data): birth weight stays for now as an illustration of the method only, as the
  note's Caveats paragraph says; no switch to Chile yet.
- **Online threshold learning** (this year's student project, since 2026-12-03): online
  thresholds stay out of this paper (see "Out of scope"). Notes in `../manuscript/`:
  `online_regret.tex`, `online_regret_stronger.tex`, `online_regret_upper.tex`,
  `online_regret_sharp.tex`, and the data-settings note `online_settings.tex`.
  - **Adaptive retrieval** (`online_settings.tex` §4.1; PopQA with Qwen3-8B on Great Lakes,
    a 4,000-unit pilot and a 20,000-unit pool). First stage (author, 2026-12-06): the
    seven randomized prompt settings plus a text score, fitted to log(Q + 0.05). The text
    score is a ridge fit on character n-grams of the question's subject entity and on its
    relation type (one column in all), fitted on the pilot and frozen
    for the pool. A threshold on log(Q + 0.05) is a threshold on Q, so the policy class is
    unchanged. Relation-type dummies, adopted earlier the same day, were dropped.
  - **Learning to defer** (`online_settings.tex` §4.2; recorded 2026-12-22): a model
    cascade on GSM8K, Qwen3-4B and Qwen3-1.7B as the small models against the same
    Qwen3-32B answers, a 20,000-unit pool (5,000 problems x 4 draws), score
    log(Q + 0.001), no unrelated text among the randomized settings (author, 2026-12-16:
    "Run the pool"). One agent finding stays open for the student project: Saketos et
    al. (2026, arXiv:2610.15128) study the same setting and show that a greedy rule can
    lock in. A second pool of the same size uses MMLU-Pro questions (author, 2026-12-21:
    "Run MMLU-Pro pool"; recorded 2026-12-28).
  - **Main rule of the regret note** (author, 2026-12-22: "Replace the note"; replaces
    "Leave the note" of the same day): the pooled epoch-greedy rule (EG-pool), which
    re-estimates the threshold from all units so far. The rule that re-estimates from
    the last epoch only had the most regret in every replay; it stays in
    `online_regret.tex` under the name EG, because the addenda cite its bound.

## How we work

- **Direction:** set by the advisors (Banerjee, Ritov).
- **Agents:** Claude is the main agent, and the author assigns tasks per request. Codex
  works under the same protocol (`COLLABORATION.md`).
- **Notebook to paper:** `../manuscript/this_week.tex` is the working notebook. Once a result
  is verified and the author approves it, port it into `differing_slopes.tex`.
- **Prose:** plan first, then write one paragraph at a time (see `COLLABORATION.md`).
- **Author's read-through** (2026-12-15): the author is reading the main text on
  Overleaf paragraph by paragraph. `[Check]` at the start of a paragraph or caption
  marks one the author has not cleared. Agents never remove a marker, and edit a
  cleared (unmarked) paragraph only when the author asks. `[Check: Consider Delete]`
  (2026-12-25) marks text that could be cut for length, and `[Check: ...]` (2026-12-26)
  says inside the brackets what the agent recommends changing. Both print in red
  (`\textcolor{red}{[Check: ...]}`, 2026-12-27). The author decides, and both count as
  a `[Check]`. `[TODO: ...]` (2026-12-27) is the other way round: an instruction from the
  author to the agents. Do them when the author says to check the TODOs, not before;
  remove each one when it is done, and put `[Check]` on the paragraphs that change.
  The author also writes these as `[Todo: ...]` and, on an agent's note, `[Do this: ...]`
  or `[Do this, then leave check: ...]` (2026-12-29); all are instructions of the same kind.
  Since 2026-12-29 every mark prints in red, the plain one too: write
  `\textcolor{red}{[Check]}` (this also works after `\item` and `\begin{proof}`, so `{}[Check]`
  is no longer needed).
- **Session start** (author, 2026-12-20): a session reads the checked briefs of the two
  prior papers (`briefs/`), not the papers; our own paper is still read in full.
- **Data catalogue** (author, 2026-12-16): every data source has a record in
  `experiments/datasets/catalog/`. The author's verdict (`catalog/author.json`) is kept
  apart from the agents' and takes precedence; read it before dropping or reviving a
  source.
- **Judging a data source** (author, 2027-01-01): a best threshold at an end of the
  candidate range does not by itself rule a source out; such sources stay in for now,
  since another cost can move the threshold.
- **Tasks from the status page** (author, 2026-12-16): a task under "Tasks added on the
  status page" in `../manuscript/TODO.md` comes from the author. Fetch before reading
  the board.
- **No files in the paper's text** (2026-10-21): the paper names no files, scripts,
  run directories or commits. References kept for the agents go in LaTeX comments.
- **Computing** (author, 2026-11-13 to 2026-11-15; confirmed 2026-11-16): heavy
  simulations run on Great Lakes under `stats_dept1`, split into parallel array tasks
  sized from a short test job, asking for no more time or memory than needed; all raw
  results are copied back to the Mac and kept. Procedure in
  `experiments/cluster/README.md`.
- **Cluster spending** (author, 2026-11-19: "I dont want to stand out", "lets be a bit
  more careful"): keep Great Lakes spending modest next to the rest of the department.
  Before any run expected to use more than about 500 CPU-hours (about $7.50), state the
  cost in CPU-hours and dollars and wait for the author's yes; default to the cheaper
  settings (499 bootstrap draws, the smallest n that answers the question, the largest n
  only where large-n behavior is the point). Run simulations on the cluster, not the Mac
  (author, 2026-11-19: anything that could reasonably run on the Mac is cheap enough on
  the cluster). Check the
  author's monthly cost with `my_usage` before submitting. Context: in November 2026 the
  author was 4th of 49 users of stats_dept1/2 at $194 (9% of the department's spend),
  24th of 108 over the fiscal year.
- **Statistics vocabulary** (2026-11-10): the author prefers terms from statistics to
  terms from econometrics, in every manuscript file outside `prelim/`. Approved
  mapping:
  - Q is "the score" (not "running variable"; §2.1 glosses the RD term once);
  - T = gamma'X-tilde is "the linear predictor" (not "index"): "estimated linear
    predictor" (not "generated index"), "score decomposition" (not "latent-index
    decomposition"), "density fold" for the fold that fits g, rho_X and the trim
    endpoints (not "index fold");
  - "spline approximation/basis/coefficient" (not "sieve");
  - "gradient" for a derivative in gamma, else "coefficient"/"component" (not
    "loading");
  - "utility" (not "welfare"); "independent noise" (not "exogenous noise");
    "confounding" (not "endogeneity"). Exception: the abstract keeps "tackle
    endogeneity", as the author wrote it (2026-11-30: "Do not change endogeniety").
  Second pass (2026-11-11): "score regression" (not "first stage"; "score-regression
  fold" for I_gamma, "the error in gamma-hat"); "estimated residual / covariate" (not
  "generated residual / regressor"; "data generated under ..." stays); "units at the
  threshold" (not "marginal units"; "marginal density" stays; Lemma C1 (Proposition 2 from 2026-11-19 to 2026-12-21) is the
  "Threshold-derivative representation"); "set of candidate thresholds" for Phi (not
  "policy set") and "class of threshold rules" (not "policy class"). Section 1 cites
  the statistics literature on individualized treatment rules (Murphy 2003; Qian and
  Murphy 2011; Zhao et al. 2012) beside policy learning.
  Third pass (2026-11-11): the outcome-fold regression is the "partially linear fit"
  (or "partially linear regression"); "outcome model", "outcome equation" and "outcome
  fold" stay.
  Fourth pass (2026-11-12): the outcome fold is the "partially linear fold", with
  subscript beta (I_beta, P_beta, psi_beta, n_beta, E_beta; the role set
  {gamma, beta, T, U}). A_out, L_out and r_out keep "out".
  Fifth pass (2026-11-18, review-6 m21, m49, m55; author marked "x"): the psi's are the
  "role influence functions" (not "role scores"); F* and F_phi the "(supported)
  derivative integrand" (not "score integrand"); "first-order term" (not "score term");
  "fit of the linear predictor" (not "first stage"), "estimated residuals" (not
  "first-stage residuals"); one name per estimator, "rotated average" and "pooled
  maximizer". "Score" now means only Q and the score regression (the likelihood scores
  of the pathwise remark excepted).
  Sixth pass (2026-12-25): U-hat_epsilon is the "empirical utility function" (not "criterion"
  or "fitted criterion") and U_epsilon the "population utility function" where the two need
  telling apart. nu is the outcome error of Section 2.1, with b(eta) = E(nu | eta); the
  effect vector (alpha(e) - c, beta_2^T)^T is alpha-tilde(e), formerly nu(e).
  Kept: "representer", "latent ability", "Error in variables" and "Policy learning"
  (keywords), and literature names such as "single-index model", "policy learning",
  "marginal policy change". LaTeX labels keep their old keys. Propose any further
  rename to the author first.

## Open questions for the author

- **Taxi rows at eps = 0.125 and 0.15: how to word them.** The run is done (2027-01-01):
  $12.31 [$11.79, $12.76] and $11.78 [$11.02, $12.41]. The second interval does not
  contain the main estimate $12.87, and the supplement says the eps rows' intervals all
  contain it and that the estimate moves by about 21 cents at most. The rows are not in
  the paper until the author decides the wording.
- **Appendix 7.1 table: which candidate range.** The rerun on Phi = [-1.5, 1.5], where
  (A2)(i) holds, gives the same conclusions as the table on [-3, 3] in the paper. The
  author decides whether the table is replaced and the sentence that the theory does not
  formally cover the design is dropped.
- **Side tracks are a priority of the week of 2027-01-01; which one is not named.**
- **A tracked supplement file in the RSS layout?** The daily build makes one in the build
  folder only.
- **GLM note: which worked example.** Waits for more data (author, 2026-12-22).

The author's note "[Need to read these papers again]" on the prior-work paragraph of
Section 1 is a reading reminder; the positioning stands (author, 2026-12-15).

## Updating this file

- **When a decision changes:** whenever the author makes or changes a scope or
  methodology decision, the agent in that session:
  - edits the affected line here;
  - adds a row to the decision history below;
  - writes the supporting research-log entry;
  - commits all of these together.
- **Weekly review:** once a week, an agent reads the research-log entries and task-board
  changes since "Covers decisions up to". It lists the proposed changes to this file for
  the author. After the author confirms, it applies them, updates both dates at the top,
  and commits and pushes. If nothing changed, it updates only "Last reviewed".
- **Tools (Claude):** both skills live in the workspace's `.claude/skills/`, which is not
  tracked in git.
  - `/perfrdd-start` briefs a new session from this file.
  - `/perfrdd-scope-review` runs the weekly review as a question-and-answer session with
    the author.
  - A desktop-app scheduled task, `perfrdd-weekly-scope-review`, starts the review every
    Monday at about 9:00. It runs only while the app is open, or on its next launch.
  - A second one, `perfrdd-daily-rss-render` (author, 2026-12-29), runs `tools/build_rss.py`
    every morning at about 8:10: the main paper and the supplement in the RSS template, built
    from `origin/master` into `../_build/rss/`. The supplement's RSS file exists only in that
    build folder. The task edits and commits nothing.
- **Authority:** only the author's decisions change this file. An agent's own findings go
  to the research log and are listed under "Open questions" until the author decides.

## Drift check (the author asked to be told)

At the start of every session, and before any scope or methodology change, the agent
checks the three conditions below. If any one holds, it tells the author plainly before
doing other work.

1. **Stale review:** "Last reviewed" is more than 7 days old.
2. **Unrecorded decision:** a research-log entry dated after "Covers decisions up to"
   records an author decision that this file does not reflect.
3. **Conflicting work:** the work about to be done, or recent commits, conflicts with this
   file. Examples: a different estimator, a dropped requirement, or an edit to a parked or
   frozen item.

When the author asks for something that conflicts with this file, the agent says so and
asks whether to update the file first.

## Decision history

| Date | Decision | Source |
| --- | --- | --- |
| 2027-01-01 | The estimator (split, four fits, maximization, rotation) is Algorithm 1 at the end of Section 3.4 | Author: "Draft the algorithm", then "Put it in"; log "Paper: the estimator is written as Algorithm 1"; manuscript e21bb7a |
| 2027-01-01 | Section 7 gets no remark on the convergence rate without independence of X and eta, unless a referee asks for one; the rate check and its script are kept. Closes the open question of the 2026-12-22 review | Author: "Ignore the section 7 remark for now. Not an important part unless a referee asks for it"; log "Section 7 gets no remark on the rate without independence"; manuscript task closed |
| 2027-01-01 | Supplement: the spline facts the proofs use are Lemma A2 in Appendix 1.3; no printed contents list (numbered parts stay) | Author: "Put it in" and "remove the table of contents in the appendix"; log "Supplement: spline facts as Lemma A2"; manuscript 04295d4 |
| 2027-01-01 | Weekly review (started 2026-12-28): the paper's length is right with no page target, the author decides mark by mark; the Appendix 7.1 (then Appendix 6) simulation is rerun on a narrower candidate range so that (A2)(i) holds, the paper's table unchanged until the author decides; the taxi rows at eps = 0.125 and 0.15 and the Section 7 rate check are run now; goal, positioning, model, target, theory, estimator, inference, simulations, application, out of scope, side tracks and how we work confirmed unchanged; priorities: the read-through marks, this week's run results, side tracks | Author: "a,a,b (and run it and let me know), a (run now)" to the four round-1 questions; "Still right" for each section; log "Weekly scope review" (2027-01-01) |
| 2027-01-01 | The main paper and the supplement are built in the RSS layout at the start of every day, from the manuscript's `origin/master`, into `_build/rss/` (`tools/build_rss.py`, scheduled task `perfrdd-daily-rss-render`) | Author: "at the start of every day, create the rendering of the differing slopes main paper and appendix into the rss format"; log "Weekly scope review" (2027-01-01); code ea0ec4a |
| 2027-01-01 | Recorded from the log of 2026-12-22 to 2026-12-29 on the author's "a": Sections 4.2 and 4.3 are one Section 4.2, rewritten around the Taylor expansion (2026-12-25); nu is the outcome error and the effect vector is alpha-tilde, "empirical utility function" replaces "fitted criterion" (2026-12-25); Section 1 says what the score model buys and costs and explains the supported population (2026-12-25); text that could be cut is marked `[Check: ...]` with the recommendation inside the mark, printed in red, and the author decides on each (2026-12-25 to 12-29); Section 5 is "Simulation studies" and Section 6 "Real data analysis" (2026-12-26); Section 4.1 restates (A1) (2026-12-27); agents carry out `[TODO: ...]` marks when the author says to check the TODOs (2026-12-27); tables show the results and the text does not recite them (2026-12-29); the MMLU-Pro pool is the second learning-to-defer pool (2026-12-22) | Author: "a" (2026-12-28); logs "Sections 4.2 and 4.3 combined", "Section 4.2 rewritten around the Taylor expansion", "nu is the outcome error, the effect vector is alpha-tilde", "Section 1 says what the score model buys and what it costs", "Candidates for cutting are marked in the paper, the author decides" and its follow-ups, "Tables show the numbers, the text does not repeat them", "Every `[Check]` mark prints in red", "Learning to defer: the MMLU-Pro pool"; log "Weekly scope review" (2027-01-01) |
| 2027-01-01 | Supplement restructured: Appendix 5 keeps the theory extensions, the taxi material is the new Appendix 6, the differing-slopes simulation moves into Appendix 7; contents list, numbered parts, tables S1 to S19. Wording is rewritten later with the author | Author: "Fix layout and navigation. Fix structure for now, and then I will rewrite with you"; log "Supplement: layout, navigation and structure"; manuscript 990627e |
| 2027-01-01 | A best threshold at an end of the candidate range does not by itself rule a data source out; `hospital_340b`, `us_tracts_qct`, `tx_index_2013`, `lending_roi` and `fl_grades_2002` are candidates again | Author: "No, not enough for now. It's fine to leave them in for now."; log "A best threshold at an end of the range does not rule a data source out" |
| 2026-12-29 | The proposition on a unique interior optimum leaves the main text for Appendix 3 (Proposition C2), with a short summary in Section 2.4; the two corollaries of Section 4.2 are merged into Corollary 1 with parts (i) and (ii); Section 3.2 and two passages of Section 4.2 are shortened. Partly reverses the 2026-12-21 row on Section 2.4 | Author's `[Do this: ...]` notes in the paper (Overleaf 307c5e8, 7eab650) and "I want you to work on sections 1-4. I gave you a few Todos"; log "Sections 2 to 4: the author's five Do-this notes"; manuscript 342f535 |
| 2026-12-25 | The novelty claim ("no existing method under a score model ...") stays out of Section 1, and so out of the paper; the author had removed the sentence on 2026-12-21 | Author: "Keep it out"; log "The novelty claim stays out of Section 1"; manuscript f8f9828 |
| 2026-12-23 | The assumptions are labelled (A1)-(A7) in one sequence, the single crossing first as (A1); replaces the "Assumption 1-7" style of the row below, same numbers, content unchanged | Author: "I still like the (Ax) simplification, can we revert to that?"; log "The assumptions are labelled (A1) to (A7)"; manuscript 7bdc1fb |
| 2026-12-23 | The assumptions are numbered 1-7 in one sequence: the single crossing is Assumption 1, (A1)-(A6) become Assumptions 2-7 and (A4') becomes Assumption 5'; content unchanged | Author: "That numbering system is terrible. Please renumber everything."; log "The assumptions are numbered 1 to 7"; manuscript f528b6b |
| 2026-12-22 | Online side track: the pooled epoch-greedy rule (EG-pool) is the main rule of the online regret note; the last-epoch rule stays as EG. Replaces "the online notes are left as they are" of the weekly review for the pooling finding (recorded here 2026-12-25) | Author: "Replace the note"; log "Online regret note: the pooled rule is now the main rule"; manuscript d7988fc |
| 2026-12-22 | The candidate set Phi contains the deployed threshold phi_0; the quantile assumption (A6) is dropped from Section 4.1 and the fold partition becomes (A6) | Author: "do that"; log "(A6) dropped, the candidate set contains the deployed threshold"; manuscript d683afd |
| 2026-12-22 | (A4) replaced by a stronger, more interpretable assumption: one continuous covariate that affects the score, the others possibly discrete; the former condition is kept as (A4') in Appendix 2 for the proofs and the taxi result | Author: "im fine wiht something strong as long as it is reasonable (and its more interpretable)", "what about discrete covs?"; log "(A4) becomes one continuous covariate"; manuscript 8385572 |
| 2026-12-22 | Weekly review: Section 4.3 drops the reason given for having no bootstrap proof; taxi rows at eps = 0.125 and 0.15 go into the supplement's robustness table with the share of rides and bootstrap intervals (run priced first); the Section 7 remark on the rate without independence waits for a rerun of the check; GLM note's worked example waits for more data (birth weight an illustration only); Chile same-year enrollment is the leading two-score candidate, not chosen; the online notes are left as they are, with the pooling and Saketos et al. findings open; goal, positioning, model, target, theory, estimator, inference, simulations, application, out of scope and how we work confirmed unchanged | Author: "(a)(c)(a)(a)" to the four round-1 questions; "Rerun first", "Candidate, keep looking", "Leave the note"; "Still right" for each section (2026-12-22); log "Weekly scope review" (2026-12-22) |
| 2026-12-22 | Recorded from the week's log on the author's "(a)": Proposition 3 states derivatives only (2026-12-18, manuscript a803e9b); sessions read briefs of the two prior papers (2026-12-20); the data catalogue holds the author's verdicts, which take precedence (2026-12-16); a task added on the status page comes from the author (2026-12-16); learning to defer on GSM8K is a second online setting (2026-12-16); false lines are a check for binary settings (2026-12-16) | Author: "(a)" (2026-12-22); logs "Proposition 3 needs only the derivative", "A smaller session start", "Catalogue of every data source", "Follow-up: tasks can be added and removed on the status page", "Learning to defer: the 20,000-unit pool", "False lines"; log "Weekly scope review" (2026-12-22) |
| 2026-12-22 | The 811 outline (`811.tex`) and the response to the referee (`response_to_referee.tex`) are removed from the manuscript repository, and the rule that pushes keep the outline in step is dropped | Author: "Remove 811 and the referee review stuff"; log "811 outline and referee letter removed; bootstrap note assumes the single crossing"; manuscript b215751 |
| 2026-12-22 | (A1) split: the single crossing (A1)(iii) becomes Assumption 1 in Section 2.4; M_0(e) and M_1(e) are defined in Section 2.3; (A1)(i)-(ii), on the fitting intervals and overlap, stay in Section 4.1; the conditions of the results are unchanged | Author: "Do we need A1 in section 4 or should we move that to section 2", then "yes, split A1 like that and push"; log "(A1) split: the single crossing moves to Section 2.4"; manuscript f286b40 |
| 2026-12-21 | Section 2.4 states reasonable conditions for a unique interior optimum: new Proposition 2, a short special case of Proposition C1, with Remark 2 (one example, can be weakened; weaker conditions in Appendix 3); the derivative formula becomes Lemma C1; partly reverses the 2026-11-11 move to Appendix 3; (A1)(iii) and the theorems unchanged | Author: "Does 2.4 really belong there? ... Wouldnt it be better to give some reasonable conditions where this is satisfied?", then "yes, rewrite 2.4 with the conditions and push" and "add a remark that this is an example, and that these assumptions can be greatly weakened"; log "Section 2.4 states conditions for a unique interior optimum"; manuscript a164396 |
| 2026-12-21 | Proposition 1 stated on the trim window [l_0, u_0] instead of a general interval, with a note that the condition can be weakened to any interval; proof, (A1)(ii), estimator and theorems unchanged | Author: "why dont i just use l_0 and u_0 in the proposition?", then "And maybe add a note that this can be weakened"; log "Proposition 1 on the trim window" |
| 2026-12-16 | (A1)(ii) weakened using X independent of eta: overlap on J plus one nonsingular matrix per arm, at the end of J where that arm's half-space is largest; Proposition 1 restated for an interval with a direct proof, moved to Appendix 3; estimator and theorems unchanged | Author: "can we think about how these invertibility constraints can be simplified if we assume X and eta are independent?", then "Implement" (2026-12-16); log "Weaker (A1)(ii): one matrix per arm"; manuscript 1106203, ef799d6 |
| 2026-12-15 | Two scores: binary outcomes are allowed, fitted with a logit in each arm; this replaces "continuous outcomes only" (2026-10-28) for this side track | Author: "Note that we now have abilitiy to deal with binary Y", then "Yes, rerun Chile" (2026-12-15); log "Two-score estimator with a logit; the Chile samples again" |
| 2026-12-15 | Weekly review: "How we work" records the author's read-through (`[Check]` marks a paragraph not yet cleared; agents never remove a marker and edit a cleared paragraph only when asked); main paper 34 pages after the Section 2.4 cut, still no targeted trim; positioning stands, the "[Need to read these papers again]" note is a reading reminder; dose schedules: still no setting chosen, keep searching (UI job-quality results of 2026-12-10 noted); goal, positioning, model, target, theory, estimator, inference, simulations, application, out of scope, side tracks and how we work confirmed unchanged | Author: "All recommended", then "Yes, (a) for all four" to the four round-1 questions; "Still right" for each section (2026-12-15); log "Weekly scope review" (2026-12-15) |
| 2026-12-08 | Dose schedules: placebo tests are reported beside the estimate and do not by themselves rule a setting out (closes the open question of the same day's review) | Author: "not sure if we need placebo tests? theyre good but not necessary? are they?", then "Report only" (2026-12-08); log "Follow-up: placebo tests are reported, not a screen" (2026-12-08) |
| 2026-12-08 | Weekly review: main paper 35 pages after the three figures of 2026-12-05/06, still no trim; dose schedules: no setting chosen after the placebo runs, keep searching for data before choosing; the UI no-budget number (3.0 weeks) left as it is for now; whether placebo tests are required is an open question; goal, positioning, model, target, theory, estimator, inference, simulations, application, out of scope, side tracks and how we work confirmed unchanged | Author: "a,a,c,c" to the four round-1 questions (2026-12-07/08); "Still right" for each section (2026-12-08); log "Weekly scope review" (2026-12-08) |
| 2026-12-06 | Online threshold learning (student project, side track), adaptive retrieval: the first stage is the seven randomized settings plus a frozen text score, fitted to log(Q + 0.05); relation-type dummies, adopted earlier that day, dropped. Side-track bullet added to this file on 2026-12-07 | Author: "Let's just add the first two, and then use a log scale", then "so only include text score then" (2026-12-06); log "Adaptive retrieval: covariates from the question text and a log score scale" (2026-12-06); recorded on the author's "Yes, add it" (2026-12-07), log "Scope file: adaptive-retrieval first stage recorded" |
| 2026-12-05 | Dose schedules (Treatment Intensities): binary outcomes are allowed, handled with the logit machinery of the GLM note; this replaces "continuous outcomes only" (2026-11-02) for this side track; the interpretability criteria stay | Author: "For the differing intensities setting, I'm also fine with binary outcomes too, since we have machinery to tackle that" (2026-12-05); log "Dose schedules: binary outcomes allowed" |
| 2026-12-03 | Taxi location-scale alternative reported as a range, $12.45 to $12.75, instead of $12.45 alone; the upper end is the combined spline-score and location-scale row ($12.75 [$12.21, $13.14], paired difference from the main estimate -$0.12 [-$0.70, +$0.31]); §6.3 and §7 changed to match | Author: "Draft a revision", then "Apply all three" (2026-12-03); log "Taxi: location-scale alternative becomes a range" (2026-12-03); manuscript 1dd08bf |
| 2026-12-02 | Bootstrap proof (Theorem H1, Appendix 8 since 2026-11-30) taken out of the paper and kept as an in-progress note, `bootstrap_validity.tex`, to bring up later (for example in review); supplement back to Appendices 1-7; main text back to "supported by simulation, not proved", keeping the 2026-11-29 coverage summary; minor fixes and external theorem numbers wait in the note (revises 2026-11-30 "Add it to the appendix") | Author: "keep the bootstrap validity theorem as an in-progress item outside of the appendix, only to be brought up later, such as during review"; "Standalone note" (2026-12-02); log "Weekly scope review" (2026-12-02) |
| 2026-12-02 | Taxi: the row with the effect also linear in log distance ($13.30) is dropped, with one validation sentence kept in Appendix 5; the effect stays linear in distance; the range across rows where the effect varies with distance is $11.76 to $13.15 again ($1.39 wide instead of $1.54) | Author: "Keep the linear distance one. You should get a narrower interval right?"; "Drop row, keep a sentence" (2026-12-02); log "Weekly scope review" (2026-12-02) |
| 2026-12-02 | Taxi score and X-eta dependence (open question since 2026-11-18): add one comparison row with the spline score (R3-E1) and the location-scale fit together, run on Great Lakes with the cost stated first | Author: "Add the combined row" (2026-12-02); log "Weekly scope review" (2026-12-02) |
| 2026-12-02 | Headline taxi interval (open question since 2026-11-17): resample rides, $12.87 [$12.56, $13.18]; days and day-hours stay robustness rows | Author: "Rides as headline" (2026-12-02); log "Weekly scope review" (2026-12-02) |
| 2026-12-02 | Abstract: the author's Overleaf rewrite of 2026-11-19 is the record; it no longer states the novelty claim, which stays in §1; "tackle endogeneity" kept (2026-11-30) | Author: "Scope follows my abstract" (2026-12-02); "Do not change endogeniety" (2026-11-30); manuscript 9a9a963; log "Weekly scope review" (2026-12-02) |
| 2026-12-02 | Weekly review: main paper 33 pages after the 2026-11-29 writing fixes, no trim for now; recorded without change: X independent of eta kept (2026-11-30), full-sample reuse as a §5.2 paragraph (2026-11-19, manuscript 3396717), §5 recast as question-test-results-conclusion and §6 cut to the companion papers' depth (author's requests, 2026-11-19, manuscript 87ef34e, e2bb7e7), the fifth key word (2026-11-23, manuscript 6eafcda), the RSS-template preview (2026-11-30, manuscript b5ba4cd); goal, positioning, model, target, theory, estimator, simulations, application, out of scope and how we work confirmed unchanged | Author: "No trim for now"; "Still right" for each section; "Still right, with update" for the estimator (2026-12-02); "We are not relaxing the independence" (2026-11-30); log "Weekly scope review" (2026-12-02) |
| 2026-11-23 | Target journal JRSS-B for now (not final), replacing Biometrika style; reformatted with article.cls (12 pt, A4, double-spaced); Appendices 1-7 split into a Supplementary Material document; main text not trimmed (32 pages with references against the 30-page guidance) | Author: "I want to change the format to JSRRB"; "jrssb is the goal for now, but its not final. please reformat"; article.cls; "Split only" (2026-11-23); manuscript 291b46a |
| 2026-11-19 | Treatment Intensities (dose schedules, UI): the goal stays "fewer weeks paid at today's benefit spending" for now, a stylized proof-of-concept goal (cost side only); the open alternative is a welfare goal, insurance value of benefits minus their cost, which needs one assumed parameter | Author: "Keep it as is for now" (2026-11-19), after the options were laid out; log "UI goal kept for now" |
| 2026-11-18 | Simulations for predicted referee concerns, not built from the taxi data (the plasmode design dropped); all five run; the author chose the cheaper plan, but the full run went through when the login dropped (about 5,200 CPU-hours); a spending rule added under How we work (2026-11-19) | Author: "do all five"; "its better if the simulations are not from taxi"; "lets be a bit more careful"; log "Simulations for the predicted referee concerns; Appendix 6 rerun with the four-role estimator" (2026-11-18); manuscript 1aabdca |
| 2026-11-19 | Review-6 round 2: the author decided the remaining items in chat; identification stated as Proposition 1; the application framed as a demonstration with a stated range; (A1)(iii) and Proposition 2 trimmed; Appendix 6 says its runs use full-sample and cross-fit fits; back matter uncommented; m3, m8, m9, o3 left as they are; m59 open | Log: "Review-6 round 2" (2026-11-19); manuscript e862b51 |
| 2026-11-18 | Review-6 writing pass: the author marked the change items in check-off boxes; 34 applied, among them the §1 reorder (prior work before the gap, "purpose" sentence dropped), the price as three assumptions, i.i.d. observations stated in §2.1 and §4.1, and the renames above (q_p, Delta_n, B_l/B_u/B_v, m, n_min, zeta_gamma; role influence functions, derivative integrand, rotated average, pooled maximizer, fit of the linear predictor); m12 (contribution pointers) declined; Figure 1 redraw left as a todo box | Log: "Review-6 change items applied" (2026-11-18); manuscript 5a071bc |
| 2026-11-17 | Simulations add designs like the application: first-stage R^2 0.1-0.9 and 11% treated (author's request), and a taxi-like design; the taxi intervals add a day-resampling bootstrap (author: free rein overnight to run what makes the paper better) | Log: "Coverage across the first-stage R^2 and the treated share; taxi bootstrap by day" (2026-11-17) |
| 2026-11-16 | Weekly review: taxi use case R2-E1 is final ("for now" dropped); computing rule added under "How we work" (Great Lakes, stats_dept1, parallel arrays sized from a test job, no over-request, keep all raw data); dose-schedule candidates ranked by interpretability; §5 status updated (Table 2 and the non-Gaussian check in the nonlinear design; the 2026-10-20 to-do list done); coverage runs added (64k to 500 data sets, t5 and mixture designs; the quadratic design, also chosen, already has its coverage table); the unreviewed rows of 2026-11-09 to 2026-11-12 confirmed; every other section confirmed unchanged | Log: "Weekly scope review" (2026-11-16) |
| 2026-11-12 | Taxi §6: daytime sample kept as the main sample after an all-hours trial (score on fare + surcharge, daytime in the effect: \$12.42, but the score model fits worse at night), all hours a robustness row; §6.1 frames keeping every fare as an extension (no RDD neighborhood); the paper writes Q = sqrt(fare) | Author: "use all hours, but daytime as an indicator. Make it clear that this is an extension ..."; "lets use \qrt{fare}"; "Back to daytime" (2026-11-12); log "Taxi §6: all hours tried and set aside"; manuscript 1295258 |
| 2026-11-12 | Section 5 displayed design: alpha(eta) = 2 + 0.4 eta + 0.8 tanh(1.5 eta), b(eta) = eta^2/2 + 0.3 sin(2 eta) ("beta" read as b); Tables 1 and 3 rerun in it; the bootstrap coverage rerun (Table 2) deferred as a to-do; §5.4 reframed as the small-sample design | Author: "I want a nonlinear alpha and beta in section 5. Use one of the new ones. Choose a good one, and make the changes now"; "push"; "lets not do bootstrap for now, but leave it as a to do" (2026-11-12); code d98ecd8, manuscript 1454fb6 |
| 2026-11-12 | Outcome fold renamed the "partially linear fold", subscript o -> beta in the paper (I_beta, P_beta, psi_beta, n_beta, E_beta); "regression fold" was not used because it would clash with the score-regression fold | Author's choice when asked (2026-11-12); manuscript b31c8f4 |
| 2026-11-12 | Introduction trimmed to about 1,400 printed words: proof-tools sentence moved to the §4 opening; policy learning folded into the bounds group (they need overlap); the "covariate composition" item dropped from §1's contributions list (the supporting point in "Main contribution" above is no longer listed there) | Author: "do all of those" (2026-11-12); manuscript a4bd465 |
| 2026-11-12 | Introduction and abstract rewritten (admissions running example, taxi at the end); prior-work comparisons corrected (Marinescu et al. credited and compared; policy-learning contrast is overlap; Rokkanen, Yata, Bertanha added); abstract follows the body, no symbols, alphabetical key words | Author: "Yes, fix and rewrite this whole thing ... Fix all prior work. Abstract should match the body"; "Do the same with the abstract"; "yes" (2026-11-11/12); manuscript e6da428 |
| 2026-11-11 | Second length pass from a whole-paper cut review: all main-text cuts (incl. abstract sentence 2 and the §1 confounding sentence; §2.3 trimming sentences moved to §6.2; knot rules to Appendix 2), supplement cuts except Appendix 1's list and the Appendix 2 outline; Appendix 7 kept. Main text ends on page 18 (about 10,000 printed words); PDF 65 pages. Removed text in storage/trimmed2_w*_20261111.tex | Author: "Yes, all in main. Keep lsit of appendices and the outline. Do all the others." (2026-11-11); manuscript c16103a, 3efca18 |
| 2026-11-11 | Future work and Appendix 8 removed (saved in storage/); length pass: Remarks 3-4 to Appendix 2, Section 5.3 table to Appendix 7, Section 4.1 and 6.5 discussion shortened (assumption remarks to Appendix 4), Section 1 literature tightened, Appendices 1 and 6 shortened; Appendix 7's numerical checks kept for now. Main text now ends on page 20 (about 12,000 printed words) | Author: "please remove any future work"; "trim all of those in the main and trim. G and H. keep F for now" (2026-11-11); manuscript 76983c7, 31918a5, c8030d5 |
| 2026-11-11 | Section 2.4 shortened: Proposition 2 ((U1)-(U4)) moved to Appendix 3 as Proposition C1, intuition and Remark 1 tightened, original saved in storage/; "outcome fit/regression" renamed "partially linear fit/regression" in all manuscript files outside prelim/ | Author: "Do the 2.4 stuff that you recommend. Then, rename all to partially linear regression/fit." (2026-11-11); manuscript 2d130cf, e5baf6c |
| 2026-11-11 | Second statistics-terms pass in all manuscript files outside prelim/: first stage -> score regression, generated -> estimated, marginal units -> units at the threshold, policy set -> set of candidate thresholds; cite Murphy 2003, Qian-Murphy 2011, Zhao et al. 2012 in Section 1; keep "latent ability" and the keywords | Author: "1,2,3,4. I'm fine with ability adn error in variables" (2026-11-11); manuscript 0ef0a95, 751904b |
| 2026-11-10 | Econometrics terms replaced in all manuscript files outside prelim/: index -> linear predictor, sieve -> spline, loading -> gradient/coefficient, welfare -> utility, and cutoff -> threshold, running variable -> score in the notebook, sketches and storage too (mapping under "How we work") | Author: "use linear predictor", "Do all the recommended wording changes", "implement to all files except the locked prelim ones", "Also change cutoff to threshold in those files" (2026-11-10); manuscript 5dc0f8d, merge 55c63e1 |
| 2026-11-10 | Statistics terms preferred to econometrics terms; Q is "the score" throughout (was "running variable" in seven places) | Author, 2026-11-10; manuscript 01b3fd2 |
| 2026-11-09 | Main-text material moved to the supplement (D1), originals kept in storage/; supplement now eight appendices (Appendix 8: further directions) | Log: "Follow-up: main-text material moved to the supplement (D1)" (2026-11-09) |
| 2026-11-09 | Supplement in seven appendices (old 3 split: identification; consistency and endpoint terms; extensions); unneeded old Appendix 4-5 material set aside in storage/, not deleted; (A1)(ii) and (A2) lose clauses other assumptions imply; (A4)(i) gets a sufficient-condition lemma; H stays the curvature | Log: "Submission-readiness review and pass; first E results" (2026-11-09) |
| 2026-11-11 | Binary outcomes recorded as a next-paper side track: the GLM routes, the VLBW result, and the rule that further data sets are selected for a meaningful treatment with the author choosing before a build | Log: "Binary outcomes: very low birth weight ..." (2026-11-11) and its follow-up (2026-11-11) |
| 2026-11-04 | Notation reread: renames and one name per object (outcome interval, trim window, trim endpoints, supported population); renames that touch the taxi-theory lemmas held until that port lands | Log: "Notation reread: writing pass and approved renames" (2026-11-04) |
| 2026-11-04 | R3-E1 becomes a robustness row with an identification caveat, not a co-equal use case (revises the same day's decision); J in §6 stated as fixed, no proof for an estimated J; theory-extension plan agreed | Log: "Taxi theory plan; R3-E1 is weakly identified and its score is not monotone" (2026-11-04) |
| 2026-11-04 | §2.4 rewritten around "the margin moves up"; (U1) needs log-concave f_eta only when lambda is not constant | Log: "§2.4 rewritten: the margin moves up" (2026-11-04) |
| 2026-11-04 | Taxi §6: R3-E1 (spline score, square-root fare) co-equal with R2-E1; dollar-scale S1/S2, common slope and $5–$25 sample as robustness rows; CMT an external benchmark only | Log: "Weekly scope review" (2026-11-04) |
| 2026-11-04 | Taxi theory: write out the extension of Theorem 1 for all three gaps (restricted effect block, covariate in several score columns, window capped at residual quantiles), reviewed before it goes in; the target wording covers the cap | Log: "Weekly scope review" (2026-11-04) |
| 2026-11-04 | Abstract states the novelty claim (point identification from a single deterministic threshold), folded into the root-n sentence | Log: "Weekly scope review" (2026-11-04) |
| 2026-11-04 | Two-score and dose-schedule work recorded as next-paper side tracks, worked on only when the author asks; this paper's out-of-scope list unchanged | Log: "Weekly scope review" (2026-11-04) |
| 2026-11-04 | "How we work" records the 811 rule: `811.tex` tracks the paper's sections and status | Log: "Weekly scope review" (2026-11-04); "811 course outline tracks the paper" (2026-10-27) |
| 2026-11-04 | "Threshold" throughout the paper, never "cutoff"; held notation renames applied | Log: "Held notation renames applied; \"threshold\" throughout" (2026-11-04) |
| 2026-10-27 | Taxi use case for the paper, for now: square-root fare, distance + log-distance score, effect linear in distance (R2-E1); replaces S1-E1 and S2-E1 side by side | Log: "Taxi use case: square-root fare, distance and log distance" (2026-10-27) |
| 2026-10-22 | Location-scale first stage kept as a taxi robustness check only; X independent of eta stays | Log: "Weekly scope review, short pass" (2026-10-22) |
| 2026-10-22 | Nonlinear design: reword the small-n variance excess in §5; no larger-n cells | Log: "Weekly scope review, short pass" (2026-10-22) |
| 2026-10-21 | The paper's text names no files, scripts or commits; such references become LaTeX comments | Log: "Paper text names no files" (2026-10-21) |
| 2026-10-21 | "Latent residual" becomes "residual"; "latent ability" where eta is a unit characteristic | Log: "Follow-up: residual and latent ability" (2026-10-21) |
| 2026-10-21 | eta is called the "latent ability" in the paper | Log: "Follow-up: eta is the latent ability" (2026-10-21) |
| 2026-10-21 | Positioning: differing slopes is the setting, common slope only the beta2 = 0 corollary; no "correction"/"extension" framing; no potential-outcome notation | Log: "Positioning: differing slopes is the setting" (2026-10-21) |
| 2026-10-21 | Paper notation: no DS tags; (DS1)-(DS7) renamed Assumptions (A1)-(A7); Proposition 2 conditions (U1)-(U4); Z(phi) renamed Upsilon(phi) | Log: "Notation: no DS tags; assumptions (A1)-(A7)" (2026-10-21) |
| 2026-10-20 | Weekly review: the cutoff as estimand leads the contribution; taxi §6 reports S1-E1 and S2-E1 side by side; simulations oracle-only (linear-fit contrast dropped); percentile intervals with 999 draws; a fixed spline-size rule with CV as a check; GPA stays out | Log: "Weekly scope review" (2026-10-20) |
| 2026-10-20 | All eight proof simplifications integrated: one density block, closed-form outcome representer, conditioning on the first-stage fold (old route kept in a draft-only note), centred X, least-squares centring, wider spline-size range, pruned conditions, pathwise remark | Log: "Proof simplifications integrated into differing_slopes.tex" |
| 2026-10-20 | Positioning: abstract and introduction rewritten against the four closest papers (Crippa not cited); eps sensitivity reported in §5.3 | Log: "Abstract and introduction: positioning and novelty" |
| 2026-10-19 | Notebook §5 theory ported into the paper; no efficiency or debiasing in the paper; rotated average kept with a second-order-bias remark; §6 taxi port deferred | Log: "Paper brought up to date: identification and consistency theory ported" |
| 2026-10-15 | Taxi effect nonlinear in eta and linear in covariates; eta must carry meaning; nine-way comparison in `this_week.tex` §7 | Log: "Taxi: nine-way comparison of score and effect specifications" |
| 2026-10-15 | Taxi main sample without the $5–$25 fare range; the restricted sample as a comparison | Log: "Taxi application with the four-role estimator" |
| 2026-10-14 | Treatment-effect function written alpha, with alpha(eta) = E(W \| eta) for centered X | Log: "Notation: the treatment effect is alpha(eta) = E(W \| eta)" |
| 2026-10-12 | Debiased-score alternative noted as an open question; plug-in kept for now | Log: "Why MBR's nuisance folds add no variance" |
| 2026-10-12 | Spline densities, constrained CV, rotated average, (DS5) derived, fixed eps framing, single-crossing interior optimum, oracle-only comparison, Wibisono position | Log: "Methodology decisions and prior-work check" |
| 2026-10-12 | Journal target, `differing_slopes.tex` as the paper, four roles, bootstrap, taxi only, side projects parked | Log: "Paper scope consensus with the author" |
| 2026-10-06 | Prelim stays frozen, with its fixed-assignment-only statement | `../manuscript/TODO.md` |
| 2026-09-21 | Differing slopes becomes the primary model of the final paper | `../manuscript/TODO.md`, "Final-paper direction" |
