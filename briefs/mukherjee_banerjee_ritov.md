# Reading brief: Mukherjee, Banerjee & Ritov, score-explained treatment effect (SCENTS)

**Paper.** D. Mukherjee, M. Banerjee and Y. Ritov, "Estimation of a score-explained
non-randomized treatment effect in fixed and high dimensions" (Bernoulli; our paper
cites it as `MukherjeeBanerjeeRitov2026`), with its supplement.

**What this file is for.** A session reads this brief at start-up instead of the paper
(roughly 6k tokens instead of roughly 65k). It gives the model, the conditions, the estimator
and the results, each with a line pointer into the text copy of the paper.

**Rule of use.** The brief is for orientation. Before a claim about this paper goes into
the notebook, the paper or code, open the cited lines and check the claim against the
paper itself, as `COLLABORATION.md` requires ("Check against the source before writing it
down"). The statements below keep the paper's wording; symbols are retyped in LaTeX
because the text copy scrambles displays. An item marked *(reconstructed)* was rebuilt
from a scrambled display and then confirmed against the PDF; the text copy will not show
it cleanly, so quote it from the PDF.

**Sources and line numbers.** PDFs are in `../manuscript/Papers/`. Line numbers refer to
the text copies made by `pdftotext -layout` (see the `perfrdd-start` skill):

- main: `../work/papers_txt/Mukherjee et al. - Estimation of a score-explained non-randomized treatment effect in fixed and high dimensions.txt` (1,331 lines), cited below as `M:<line>`;
- supplement: `../work/papers_txt/Mukherjee et al. - Supplement to ...txt` (5,678 lines), cited as `S:<line>`.

If a text copy is regenerated and the numbers shift, find the passage with
`grep -n 'Assumption 2.3\|Theorem 2.8'` and similar.

**Written** 2026-12-20 by Claude from a full read of the main paper and of supplement
Sections 1 and 3. **Not covered:** the high-dimensional section beyond its opening,
Assumption 3.1 and Theorem 3.12; supplement Sections 2 and 4 to 7 (the detailed proofs).

**Checked** 2026-12-20 by an agent that did not write it: every line pointer, quotation,
formula and number against the text copy, and the reconstructed items against the PDF.
Its corrections are included.

## 1. Model and target

Equation (1.2), `M:97-98`:

$$Y_i = \alpha_0\,1_{Q_i \ge 0} + X_i^\top\beta_0 + \nu_i, \qquad Q_i = Z_i^\top\gamma_0 + \eta_i .$$

- $Q$ is the score, the cutoff $\tau_0$ is known and set to $0$ (`M:39-41`).
- $X$ and $Z$ "may be identical, completely disjoint, or share several covariates"
  (`M:108-109`).
- $(\nu,\eta)$ may be dependent. With $b(\eta) \equiv E(\nu \mid \eta)$, "any
  non-parametric function", and $\nu_i = b(\eta_i) + \epsilon_i$, the model is the partial
  linear model (1.3)/(2.1), `M:130`, `M:269`:

$$Y_i = \alpha_0\,1_{Q_i \ge 0} + X_i^\top\beta_0 + b(\eta_i) + \epsilon_i .$$

- **Target:** the constant treatment effect $\alpha_0$, estimated at the $\sqrt n$ rate
  from all observations, not only those near the cutoff.

## 2. Conditions, as stated

**Assumption 1.1** (`M:103`). "The errors $(\eta,\nu)$ are independent of $(X,Z)$ and
have zero expectation."

- Weaker version, stated as sufficient (`M:159-160`): "the assumption
  $(\nu,\eta) \perp\!\!\!\perp (X,Z)$ is not necessary, all we need is that
  $E[\eta \mid Z] = 0$ and $E[\epsilon \mid X,\eta] = 0$ for $\sqrt n$-consistent
  estimation of $\alpha_0$." Remark 3.2 (`M:753-758`) says the fixed-dimension analysis
  "can be extended to the mean independence case" with "additional technical
  manipulations"; the fixed-dimension theorems are stated under Assumption 1.1.
- Identification needs $E(\mathrm{var}((1(Q>0),X) \mid \eta)) > 0$ (`M:133`), and
  "the assumption $\gamma_0 \ne 0$ is critical" (`M:146-154`): if $\gamma_0 = 0$ then
  $Q = \eta$ and $\alpha_0$ cannot be separated from $b$.
- A known non-linear link $Q = g(Z) + \eta$ "will work as long as
  $E(\mathrm{var}(1(Q>0) \mid \eta)) > 0$" (`M:157-159`).

**Assumption 2.3** (`M:469-477`). "The distribution of $(\eta,\nu)$ satisfies the
following conditions:
1. The density of $\eta$, denoted by $f_\eta$, is continuously differentiable and both
   $f_\eta$ and its derivatives are uniformly bounded.
2. The conditional mean function $b(\eta) = E[\nu \mid \eta]$ is 3 times differentiable
   and $b''$ and $b'''$ are uniformly bounded over real line.
3. The variance function $\sigma^2(\eta) = \mathrm{var}(\epsilon \mid \eta)$ is uniformly
   bounded from above.
4. There exists some $\xi > 0$ such that: $\min_{|x| \le \tau+\xi} f_\eta(x) > 0$."

**Assumption 2.4** (`M:479-488`). With $S = 1_{Q \ge 0}$, define

$$\Omega = E\big[\mathrm{cov}\big((S,\,X,\,Z b'(\eta)) \mid \eta\big)\big] + \mathrm{cov}\big((0,\,0,\,Z)\big),$$

$$\Omega^* = E\big[\sigma^2(\eta)\,\mathrm{cov}\big((S,\,X,\,Z b'(\eta)) \mid \eta\big)\big] + \mathrm{var}(\eta)\,\mathrm{cov}\big((0,\,0,\,Z)\big).$$

"Then, the minimum eigenvalues of $\Omega$ and $\Omega^*$ are strictly positive."
Remark 2.6 notes that $\gamma_0 = 0$ violates this (`M:503`).

**Assumption 2.5** (`M:490-492`). "The distribution of $(X,Z)$ satisfies the following
conditions: 1. $(X,Z)$ has a bounded continuous density function and has zero
expectation. 2. The first four moments of $X$, $Z$ are finite."

**Truncated matrices** (Remark 2.6, `M:504-515`). The estimator uses only observations
with $|\hat\eta_i| \le \tau$, so the limit variance uses

$$\Omega_\tau = E\big[\mathrm{cov}\big((S,X,Z b'(\eta)) \mid \eta\big)\,1_{|\eta|\le\tau}\big] + \mathrm{cov}\big((0,0,Z)\big),$$

and $\Omega^*_\tau$ defined the same way from $\Omega^*$. As $\tau \to \infty$,
$\Omega_\tau \to \Omega$ and $\Omega^*_\tau \to \Omega^*$.

## 3. Estimator (Section 2.1, `M:257-448`)

Split the data into three equal parts $D_1, D_2, D_3$.

1. **$D_1$:** least squares of $Q$ on $Z$ gives $\hat\gamma_n$; set
   $\hat\eta_i = Q_i - Z_i^\top\hat\gamma_n$ (`M:312-321`).
2. **$D_2$:** estimate $b'$. Keep observations with $|\hat\eta_i| \le \tau$ for a fixed,
   arbitrary $\tau$. Use a cubic B-spline basis $\tilde N_K$ on $[-\tau,\tau]$ with
   $K-1$ equispaced knots, so $K+3$ basis functions. Regress $Y$ on
   $(S, X, \tilde N_K(\hat\eta))$ and set
   $\hat b'(x) = \nabla \tilde N_K(x)^\top \hat\omega_{b,\infty,n}$ (`M:332-372`).
3. **$D_3$:** a Taylor step gives equation (2.2), `M:318-319`,
   $$Y_i = \alpha_0 S_i + X_i^\top\beta_0 + b(\hat\eta_i) + b'(\hat\eta_i) Z_i^\top(\hat\gamma_n - \gamma_0) + R_{1,i} + \epsilon_i .$$
   Replace $b'$ by $\hat b'$, write $\tilde Z_i = \hat b'(\hat\eta_i) Z_i$, and treat
   $\hat\gamma_n - \gamma_0$ as an unknown coefficient. Stack this equation with
   $Q_i - Z_i^\top\hat\gamma_n = -Z_i^\top(\hat\gamma_n - \gamma_0) + \eta_i$ on all of
   $D_3$ (equations (2.5) to (2.7), `M:379-432`). With $W_1 = (S, X, \tilde Z)$,
   $W_2 = (0, 0, -Z)$, $W = (W_1; W_2)$ and $\tilde N_{K,a} = (\tilde N_K; 0)$,
   $$\hat\theta = \big(W^\top \mathrm{proj}^\perp_{\tilde N_{K,a}} W\big)^{-1} W^\top \mathrm{proj}^\perp_{\tilde N_{K,a}} \begin{pmatrix} Y \\ Q - Z\hat\gamma_n \end{pmatrix},$$
   and $\hat\alpha$ is the first coordinate of $\hat\theta$ (`M:434-443`).
4. **Rotate** the roles of the three parts and average the three estimates (`M:444-448`).

Points the paper stresses:

- The plug-in $\hat\eta$ alone is not enough: $\hat\eta - \eta = O_p(n^{-1/2})$, and
  the first-order Taylor term is what removes the bias (`M:141-145`, `M:321-331`).
- $b$ is estimated twice. The $D_2$ fit is used only for $\hat b'$; $b$ is re-estimated
  in $D_3$. "This second re-estimation of $b$ is quite critical ... due to the presence
  of higher-order bias" (`M:401-404`).
- **Spline size, Remark 2.1** (`M:374-377`): "we choose $K \equiv K_n$ such that
  $n^{1/8} \ll K \ll n^{1/3}$".
- **Truncation, Remark 2.2** (`M:450-461`): using only $|\hat\eta_i| \le \tau$ loses
  efficiency. A growing $\tau_n \to \infty$ would recover it but needs conditions on the
  decay of $f_\eta$ and stronger smoothness of conditional expectations. The authors
  "believe our method can be extended to the entire real line by using a growing
  interval" and do not pursue it.
- The authors "believe" the estimator without data splitting has the same asymptotic
  variance, "corroborated by simulation studies" (`M:281-283`). Section 4.3 states it as
  a conjecture (`M:989-991`). No theory is given.

## 4. Results, as stated

**Proposition 2.7** (`M:523-526`). "Under Assumptions 1.1, 2.4 - 2.5, we have:"

$$\sup_{|x|\le\tau}\big|b'(x) - \hat b'(x)\big| = o_p(1).$$

**Theorem 2.8** (`M:534-543`). "Consider the estimates obtained at the end of the
previous section. Under Assumptions 1.1, 2.4-2.5:"

$$\sqrt n\,(\hat\alpha - \alpha_0) \Rightarrow N\big(0,\; 3\,e_1^\top \Omega_\tau^{-1}\Omega^*_\tau\Omega_\tau^{-1} e_1\big),$$

"whilst" for the rotated average $\bar{\hat\alpha}$,

$$\sqrt n\,(\bar{\hat\alpha} - \alpha_0) \Rightarrow N\big(0,\; e_1^\top \Omega_\tau^{-1}\Omega^*_\tau\Omega_\tau^{-1} e_1\big).$$

**Remark 2.9** (`M:545-558`): variance estimation. $\Omega_\tau$ is easy to estimate;
$\Omega^*_\tau$ "is hard as it is the variance of the efficient influence function";
the authors "believe it is better to use other techniques like bootstrap". The influence
function *(reconstructed)*:

$$\varphi(X_i,Z_i,\eta_i,\nu_i) = \Big[(S_i, X_i, b'(\eta_i) Z_i) - E\big\{(S_i, X_i, b'(\eta_i) Z_i) \mid \eta = \eta_i\big\}\Big]\epsilon_i\,1_{|\eta_i|\le\tau} + (0, 0, Z_i)\,\eta_i .$$

**Theorem 2.10** (`M:566-575`), efficiency. For the model with
$\epsilon_i \sim N(0,\tau^2) \perp\!\!\!\perp \eta_i$: "our estimator of $\alpha_0$ is
semi-parametrically efficient, i.e. its asymptotic variance
$\sigma_0^2 = \tau^2 e_1^\top \Omega^{-1} e_1$ attains the semi-parametric information
bound for this model." Here $\tau^2$ is the error variance, not the truncation level.

**Remark 2.11** (`M:578-605`). Normality of $\epsilon$ "is necessary to establish
semiparametric efficiency for least squares type methods"; homoskedasticity is needed
only for ordinary least squares. A weighted version with an estimated $\sigma(\eta)$ is
described and claimed, without proof, to be efficient under
$\nu_i = b(\eta_i) + \sigma(\eta_i)\epsilon_i$, $\epsilon_i \sim N(0,1)$.

**Bootstrap.** All data-analysis intervals are bootstrap intervals (Remark 5.1,
`M:1156-1163`). Its validity is not proved: "a rigorous theoretical undertaking is
essential to establish the claim" (Section 6.2, `M:1237-1242`).

## 5. Non-constant treatment effect (Section 6.1, `M:1177-1234`)

This is the paper's only statement on a heterogeneous effect, and it is a conjecture.

- Extended model (6.1) and (6.2):
  $Y_i = \alpha(\eta_i)1_{Q_i>0} + X_i^\top\beta_0 + b(\eta_i) + \epsilon_i$,
  $Q_i = Z_i^\top\gamma_0 + \eta_i$. The effect depends on $\eta$ only.
- "It can be shown that the estimator proposed in our manuscript based on the model with
  constant $\alpha_0$, estimates, in the newly proposed model, a weighted average of
  $\alpha(\eta)$, i.e. $E[p(\eta)\alpha(\eta)]/E[p(\eta)]$ where $p(\cdot)$ is a
  non-negative integrable function depending on other parameters" (`M:1193-1196`). No
  proof is given.
- For the unweighted $E[\alpha(\eta)]$: split in three; get $\hat\eta$ from $D_1$;
  "estimate $\alpha(\cdot)$ and $b(\cdot)$ (and their derivatives) from $D_2$ using a
  B-spline series expansion"; expand (6.1) with the correction
  $(\hat\gamma - \gamma_0)^\top Z_i\{\hat\alpha'(\hat\eta_i)1_{Q_i>0} + \hat b'(\hat\eta_i)\}$;
  re-estimate $\alpha$ nonparametrically; report
  $\hat E[\alpha(\eta)] = n^{-1}\sum_i \hat\alpha(\hat\eta_i)$. "We conjecture that this
  estimator has $\sqrt n$ rate of convergence and is asymptotically normal" (`M:1223`).
- Non-linear link $Q = g(Z) + \eta$ with unknown $g$: $\hat\eta$ converges slower than
  $n^{-1/2}$, so "we might need to estimate two or more derivates of $b$"
  (`M:1224-1234`).

## 6. High dimension (Section 3, `M:609-912`), in brief

- Setting: $\min\{p_1,p_2\} \gg n$, sparse $\beta_0$ and $\gamma_0$ (`M:618-623`).
- **Assumption 3.1** (`M:749-751`): "The errors $(\epsilon,\eta)$ are assumed to satisfy
  $E[\epsilon \mid \eta, X, Z] = 0$ and $E[\eta \mid Z] = 0$ and the conditional
  variances $\mathrm{var}(\epsilon \mid X,Z,\eta)$ and $\mathrm{var}(\eta \mid Z)$ are
  uniformly bounded from above."
- Procedure: the same three parts, with LASSO in place of least squares for $\gamma_0$
  and a debiasing step for $\alpha_0$ (two penalized regressions, then residual on
  residual; `S:175-179`).
- **Theorem 3.12** (`M:883-896`): asymptotic normality of the single-split estimator
  under Assumptions 3.1 to 3.5, 3.8, 3.9 and sparsity conditions in supplement
  Section 5.4. Rotation is not analysed here (Remark 3.13).

## 7. Simulations and data (Sections 4 and 5)

- **Fixed dimension** (`M:918-931`): $p=2$, $n=5000$, $\alpha_0=2$, $\beta_0=(1,2)$,
  $\gamma_0=(-1,1)$, $b(x)=x^3/3$; coordinates of $X$ i.i.d. $\mathrm{unif}(-1,1)$;
  $(\eta,\epsilon)$ independent $\mathrm{unif}(-1,1)$; $Z=X$, $\tau_0=0$; 500
  replications. Evidence is a histogram and a QQ-plot; no coverage table.
- **High dimension** (`M:934-974`): $n=5000$, $p=6000$, $s=3$; RMSE $0.131$.
- **Split against no split** (`M:977-991`): RMSE $0.02853$ with splitting, $0.02877$
  without, 1000 replications.
- **Islamic party and women's education, Turkey** (Meyersson 2014; `M:1018-1108`):
  $n=2629$ municipalities; estimate $0.407$, bootstrap s.e. $0.481$, 95% bootstrap
  interval $(-0.423, 1.419)$. Local methods from Cattaneo et al. give about $3.0$ to
  $3.2$ with intervals excluding zero.
- **Academic probation and later GPA** (Lindo et al. 2010; `M:1112-1154`): estimate
  $0.273$, bootstrap s.e. $0.0167$, 95% bootstrap interval $(0.249, 0.316)$.

## 8. Proof roadmap (supplement Section 1.1, `S:50-135`)

From (2.7),

$$\sqrt n(\hat\alpha - \alpha_0) = e_1^\top\Big(\frac{W^\top \mathrm{proj}^\perp_{\tilde N_{K,a}} W}{n}\Big)^{-1} \frac{W^\top \mathrm{proj}^\perp_{\tilde N_{K,a}}}{\sqrt n}\Big[\binom{R}{0} + \binom{\epsilon}{\eta}\Big].$$

- **Step 1** (`S:84-89`, proof at `S:299`):
  $W^\top \mathrm{proj}^\perp_{\tilde N_{K,a}} W / n \to_P \Omega_\tau/3$.
- **Step 2** (`S:90-97`, proof at `S:788`): the noise term equals
  $n^{-1/2}\sum_{i=1}^{n/3}\varphi(X_i,Z_i,\eta_i,\nu_i) + o_p(1)$.
- **Step 3** (`S:98-105`, proof at `S:1001`): central limit theorem,
  $n^{-1/2}\sum_{i=1}^{n/3}\varphi \Rightarrow N(0, \Omega^*_\tau/3)$.
- **Step 4** (`S:106-111`, proof at `S:1008`): the remainder term
  $W^\top \mathrm{proj}^\perp (R;0)/\sqrt n \to_P 0$.

The leading term depends only on $D_3$, which is why the three rotated estimates are
asymptotically independent and the average loses the factor 3 (`S:129-135`).

Other supplement sections: proof of Proposition 2.7 at `S:1673`; high-dimensional proofs
from `S:2011`, sufficient conditions at `S:3275`; auxiliary lemmas at `S:3387`
(Lemma 2.1, on conditional expectations given $\eta + a^\top Z$, at `S:3388`); B-spline
background at `S:3627`.

## 9. Efficiency argument (supplement Section 3, `S:1181-1672`)

- Method: the tangent-space calculation of Bickel et al. (1993, Section 3.3). Find the
  representer $s^*$ of the derivative of the functional $\alpha$ in the tangent space;
  the bound is $\|s^*\|_F^2$ (`S:1262-1277`).
- Model for the calculation (`S:1303-1313`): $\epsilon \sim N(0,\tau^2)$ with $\tau^2=1$
  for simplicity; parameters $(\alpha,\beta,\gamma,b(\cdot),s_\eta,s_{X,Z})$, where
  $s_\eta$ and $s_{X,Z}$ are square roots of the densities of $\eta$ and $(X,Z)$.
- Result: three linear equations (3.13) to (3.15) in $(\alpha^*,\beta^*,\gamma^*)$,
  solved in (3.16) and (3.17) to give the bound, which Theorem 2.10 states as
  $e_1^\top\Omega^{-1}e_1$ (`S:1605-1658`). The displays are scrambled in the text
  copy, where (3.17) has lost its inverse; this one was not checked in the PDF, so read
  it there before quoting.
- **Remark 3.1** (`S:1660-1670`): if $b$ is linear, $b'$ is constant and the efficient
  information reduces to that of the partial linear model,
  $E_\eta\{\mathrm{var}(S \mid \eta)\} - E(SX^\top)\Sigma_X^{-1}E(SX)$; the extra term is
  "the price we pay for non-linearity of $b$".

## 10. Slips in the source

Quote with care around these:

- `M:312` says "least squares regression of $Z$ on $Q$"; the formula is the regression
  of $Q$ on $Z$.
- Proposition 2.7 and Theorem 2.8 list "Assumptions 1.1, 2.4 - 2.5". Assumption 2.3 is
  not listed, although Remark 2.6 calls it "required for the standard asymptotic
  analysis".
- $S_i$ is $1_{Q_i \ge 0}$ in (1.2) and $1_{Q_i > 0}$ at `M:321`.
- $\tau$ is the truncation level in Section 2 and $\tau^2$ the error variance in
  Theorem 2.10.
- Section 4.2 gives both 500 replications (`M:959`) and 250 (`M:963` and the caption of
  Figure 2), and its text calls that figure "Figure 3" (`M:960`).
- Citation years, not a slip: the main text cites its supplement as "Mukherjee, Banerjee
  and Ritov (2023)", and Wibisono et al. cite this paper by its 2021 arXiv version.

## 11. What a PerfRDD session usually needs from this paper

- It treats a **constant** effect. Section 6.1 is all it says about an effect that
  varies with $\eta$, and that part is a conjecture without proof.
- The first-order correction $b'(\hat\eta) Z^\top(\hat\gamma - \gamma_0)$ and the
  re-estimation of $b$ in the last fold (Section 3 above).
- The spline range $n^{1/8} \ll K \ll n^{1/3}$ (Remark 2.1).
- Trimming to $|\hat\eta| \le \tau$ with a fixed $\tau$ (Remark 2.2).
- Efficiency holds only under normal errors, homoskedastic for the least-squares version
  (Theorem 2.10, Remark 2.11).
- There is no bootstrap validity theorem (Section 6.2).

For how our paper positions itself against this one, read "Closest prior work" in
`PROJECT_SCOPE.md` and Section 1 of `differing_slopes.tex`. This brief does not restate
our paper, which changes.
