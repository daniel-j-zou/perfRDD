# Reading brief: Wibisono, Mukherjee, Banerjee & Ritov, heterogeneous score-explained effect

**Paper.** K. C. Wibisono, D. Mukherjee, M. Banerjee and Y. Ritov, "Estimation and
Inference for the Average Treatment Effect in a Score-Explained Heterogeneous Treatment
Effect Model", arXiv:2504.17126v1, April 2025.

**What this file is for.** A session reads this brief at start-up instead of the paper
(roughly 5k tokens instead of roughly 55k). It gives the model, the conditions, the estimator
and the results, each with a line pointer into the text copy of the paper.

**Rule of use.** The brief is for orientation. Before a claim about this paper goes into
the notebook, the paper or code, open the cited lines and check the claim against the
paper itself, as `COLLABORATION.md` requires ("Check against the source before writing it
down"). The statements below keep the paper's wording; symbols are retyped in LaTeX
because the text copy scrambles displays. An item marked *(reconstructed)* was rebuilt
from a scrambled display and then confirmed against the PDF; the text copy will not show
it cleanly, so quote it from the PDF.

**Source and line numbers.** The PDF is in `../manuscript/Papers/`. Line numbers refer to
the text copy made by `pdftotext -layout` (see the `perfrdd-start` skill):
`../work/papers_txt/Wibisono et al. - Estimation and Inference for the Average Treatment Effect in a Score-Explained Heterogeneous Treatment ...txt`
(2,369 lines), cited below as `W:<line>`. If the copy is regenerated and the numbers
shift, find the passage with `grep -n 'Assumption 6\|Theorem 1 '` and similar.

**Written** 2026-12-20 by Claude from a read of Sections 1 to 3, 5 and 6, the design of
Section 4, the openings of the two proof sketches and the two variance formulas.
**Not covered:** the simulations on the individual effect (Section 4.4, `W:666-732`),
most of the proof roadmap (Section 7, `W:803-1242`) and the appendix proofs
(`W:1243-2369`).

**Checked** 2026-12-20 by an agent that did not write it: every line pointer, quotation,
formula and number against the text copy, and the reconstructed items against the PDF.
Its corrections are included.

## 1. Model and target

Equations (1.3) and (1.4), `W:142-143`:

$$Y_i = \alpha_0(X_i,\eta_i)\,1_{Q_i \ge \tau_0} + X_i^\top\beta_0 + \ell(\eta_i) + \epsilon_i, \qquad Q_i = Z_i^\top\gamma_0 + \eta_i .$$

- $\ell(\eta) = E[\nu \mid \eta]$ is the function Mukherjee et al. call $b$;
  "$\epsilon$ is an error orthogonal to $(X,Z,\eta)$" (`W:124`).
- $\alpha_0(\cdot)$, the individual treatment effect, "is a non-parametric function of
  both the observed background information $X$ and unobserved covariates $\eta$"
  (`W:145-146`). The results "continue to hold when $\alpha_0(\cdot)$ depends solely on
  $X$" (`W:159-160`).
- $X$ and $Z$ may be the same or share predictors (`W:232-234`).
- **Target**, equation (1.5), `W:175`: the average treatment effect on the treated at
  the fixed cutoff,

$$\theta_0 = E[\alpha_0(X,\eta) \mid Q \ge \tau_0].$$

The cutoff $\tau_0$ is given. The paper does not choose or optimize it.

## 2. Estimator (Algorithm 1, `W:346-367`; explained at `W:331-385`)

"1. Partition $\{1,\dots,n\}$ into $I_1, I_2, I_3$ of roughly equal sizes.
2. Perform OLS of $Q_i$ against $Z_i$ for $i \in I_1$; obtain $\hat\gamma$ and set
   $\hat\eta_i = Q_i - Z_i^\top\hat\gamma$ for all $i \in I_2 \cup I_3$.
3. Order $\{\hat\eta_i\}_{i \in I_2^C}$ and denote by $\{\hat\eta_{(i)}\}$ be the
   corresponding order statistics. Denote by $\{(X_{(i)}, Y_{(i)})\}$ the induced order
   on $\{(X_i,Y_i)\}_{i \in I_2^C}$.
4. Regress the first-order difference $\Delta Y_{(i)}$ on $\Delta X_{(i)}$ (where
   $i \in I_2^C$) and set $\hat\beta$ to be the coefficients corresponding to this
   regression.
5. Perform residual matching: for each $i \in I_3^T$, find $c(i)$ defined as
   $c(i) = \arg\min_{j \in I_3^C} |\hat\eta_i - \hat\eta_j|$.
6. return the estimated ATT defined as follows:"

$$\hat\theta = \frac{1}{|I_3^T|}\sum_{i \in I_3^T}\Big[(Y_i - X_i^\top\hat\beta) - (Y_{c(i)} - X_{c(i)}^\top\hat\beta)\Big].$$

Here $I_k^C$ and $I_k^T$ are the control ($Q < \tau_0$) and treated ($Q \ge \tau_0$)
observations of part $k$.

- **Two ideas** (`W:258-328`): first-order differencing on sorted $\hat\eta$ among
  controls removes $\ell$ and gives $\hat\beta$ (Yatchew 1997; Wang et al. 2011);
  nearest-neighbour matching of each treated unit to a control on $\hat\eta$ removes
  $\ell$ from the treated outcome (after Abadie and Imbens 2016, who match on estimated
  propensity scores).
- **No nonparametric fit is needed for the ATT.** Remark 3 (`W:398-404`): "our approach
  avoids the need to estimate $f$ when estimating the ATT and ITE", so there is no
  spline size or bandwidth to choose.
- **Cross-fitting**, Remark 1 (`W:388-392`): rotate the roles of $I_1, I_2, I_3$ and
  average the three estimates.
- Splitting is "for technical convenience"; "in practice, our algorithm can also be used
  without data splitting" (`W:334`, `W:339-341`).
- **Algorithm 2** (`W:414-423`): for the individual effect, regress the matched
  differences on $(X_i, \hat\eta_i)$ with any nonparametric method. No theory is given
  for it (`W:796-797`).

## 3. Conditions, as stated (`W:450-482`)

**Assumption 1 (Covariates).** "$(X,Z)$ are compactly supported, and
$0 \in \mathrm{supp}(Z)$."

**Assumption 2 (Errors).** "The error $\epsilon$ satisfies $E(\epsilon \mid X,\eta) = 0$,
$\mathrm{var}(\epsilon \mid X,\eta) = \sigma_\epsilon^2$, and
$E(|\epsilon|^3 \mid X,\eta)$ is finite. The error $\eta$ satisfies $E(\eta \mid Z) = 0$
and $\mathrm{var}(\eta \mid Z) = \sigma_\eta^2$. Furthermore, $\eta$ (equivalently $Q$)
is compactly supported."

Notation for Assumption 3 (`W:458-462`): for $\delta \in \mathbb R^{d_Z}$,
$g_\delta(b) = E(X \mid \eta - Z^\top\delta = b, Q < \tau_0)$,
$q_\delta(b) = E(Z \mid \eta - Z^\top\delta = b, Q < \tau_0)$, and $v_\delta$,
$w_\delta$, $k_\delta$ the matching conditional variance of $X$, variance of $Z$ and
covariance of $(X,Z)$.

**Assumption 3 (Smoothness of the conditional functions).** "For any
$\delta \in \mathbb R^{d_Z}$, we have $g_\delta(b)$, $q_\delta(b)$, $v_\delta(b)$ and
$w_\delta(b)$, and $k_\delta(b)$ are Lipschitz continuous w.r.t.
$b \in \mathrm{supp}(\eta - Z^\top\delta)$. Furthermore, for any sequence
$\{\delta_n\}_{n\ge1}$ that converges to $0$ and $b \in \mathrm{supp}(\eta)$, we have
$g_{\delta_n}(b) \to g_0(b)$, $q_{\delta_n}(b) \to q_0(b)$, $v_{\delta_n}(b) \to v_0(b)$,
$w_{\delta_n}(b) \to w_0(b)$, and $k_{\delta_n}(b) \to k_0(b)$."

**Assumption 4** *(reconstructed)*. "For a large enough $\tilde n$, we have
$E\big[1/\lambda_{\min}(\tilde Z^\top\tilde Z/\tilde n)^6\big]$ is finite", where
$\tilde Z$ is the $\tilde n \times d_Z$ design matrix. It is used for the Lindeberg
condition of the martingale central limit theorem (`W:493-494`).

**Assumption 5 (Model parameters).** "The non-linear function $\ell(\cdot)$ in Equation
(1.3) is Lipschitz continuous and has a bounded second derivative. Also,
$E(|\alpha_0(X,\eta)|^3 \mid Q \ge \tau_0)$ is finite."

**Assumption 6 (Density ratio).** "For $\delta \in \mathbb R^{d_Z}$ and
$b \in \mathbb R$, let $f_{0,\delta}(b)$ and $f_{1,\delta}(b)$ denote the density of
$\eta - Z^\top\delta$ at $b$ conditional on $Q < \tau_0$ and $Q \ge \tau_0$,
respectively. Then, for any $\delta \in \mathbb R^{d_Z}$ and
$b \in \mathrm{supp}(\eta - Z^\top\delta)$, $f_{1,\delta}(b)$, $f_{0,\delta}(b)$, and
$f_{1,\delta}(b)/f_{0,\delta}(b)$ are uniformly bounded and uniformly bounded away from
zero. Furthermore, for any sequence $\{\delta_n\}_{n\ge1}$ that converges to $0$ and
$b \in \mathrm{supp}(\eta)$, we have $f_{0,\delta_n}(b) \to f_{0,0}(b)$ and
$f_{1,\delta_n}(b) \to f_{1,0}(b)$."

The authors' comments (`W:483-504`):

- Compact support of $(X,Z)$ and of $\eta$ is "for technical convenience and can be
  relaxed with careful truncation arguments".
- Homoskedasticity of $\epsilon$ and $\eta$ "can be relaxed by assuming
  $\mathrm{var}(\epsilon \mid X,\eta)$ and $\mathrm{var}(\eta \mid Z)$ to be uniformly
  bounded and bounded away from zero".
- Assumption 6 is the overlap condition of matching: if treated values of $\eta$ fall
  where there are no controls, "matching becomes infeasible". It is stated for
  $\eta - Z^\top\delta$ because matching is on
  $\hat\eta = \eta - Z^\top(\hat\gamma - \gamma_0)$.

Note the difference from Mukherjee et al., whose Assumption 1.1 has the errors
independent of $(X,Z)$. Assumption 2 asks for conditional mean zero and constant
conditional variance, plus a finite conditional third moment of $\epsilon$ and compact
support of $\eta$.

## 4. Results, as stated

Throughout, $n = 3\tilde n$ and each part has $\tilde n$ observations (`W:442-444`).

**Proposition 1** (`W:510-515`). "Consider the estimator $\hat\beta$ of $\beta_0$
following the first four steps of Algorithm 1. Under Assumptions 1 to 5, the estimator is
$\sqrt n$-CAN:"

$$\sqrt{\tilde n}\,(\hat\beta - \beta_0) \to_d N(0, \Sigma_\beta),$$

with $\Sigma_\beta$ in equation (A.2), `W:1797-1806` *(reconstructed)*:
$\Sigma_\beta = \{4P(Q<\tau_0)^2\}^{-1}\,\Sigma_u^{-1}\zeta\,\Sigma_u^{-1}$.

**Theorem 1** (`W:536-542`). "Consider the estimator $\hat\theta$ of $\theta_0$
summarized in Algorithm 1. Under Assumptions 2 to 6, the estimator is $\sqrt n$-CAN:"

$$\sqrt{\tilde n}\,(\hat\theta - \theta_0) \to_d N(0, \sigma_\theta^2),$$

with $\sigma_\theta^2$ in equation (B.1), `W:2319-2330` *(reconstructed)*:

$$\sigma_\theta^2 = A_5^\top\Sigma_\gamma A_5 + 6P(Q<\tau_0)\,\sigma_\epsilon^2\,A_3^\top\Sigma_u A_3 + B + C .$$

**Remark 5** (`W:549-553`). For the cross-fitted estimator,
$\sqrt n\,(\hat\theta^{cf} - \theta_0) \to_d N(0, \sigma_\theta^2)$.

**Variance estimation** (Section 3.1, `W:556-587`). "$\hat\sigma_\theta$ is notoriously
difficult to estimate as it involves numerous nuisance parameters." The paper uses the
$n$-out-of-$n$ bootstrap variance, scaled by $\tilde n$, and says: "We empirically show
in Section 4.3 that the bootstrap estimator is consistent, and leave its proof for future
work." There is no bootstrap validity theorem.

## 5. Simulations and data (Sections 4 and 5)

- **Design** (`W:600-608`):
  $Y = (X_1^2 + X_2X_3 + \eta^2)1_{Q\ge0} + X_1 + X_3 + \eta/2 + \epsilon$,
  $Q = X_4 + \eta$; $X_1,\dots,X_4$ i.i.d. $N(0,1)$, $\epsilon \sim N(0,0.5)$,
  $\eta \sim U(-1,1)$. Then $\theta_0 \approx 1.333$ and
  $\sigma_\theta^2 \approx 11.455$.
- **ATT** (`W:610-629`): $n = 12{,}000$, 1,000 replications. Single split: mean and
  variance of $\sqrt{\tilde n}(\hat\theta - \theta_0)$ about $0.05$ and $12.5$.
  Cross-fitted: mean and variance of $\sqrt n(\hat\theta^{cf} - \theta_0)$ about $0.09$
  and $11.2$. The design has unbounded $X$, against Assumption 1; the authors note this.
- **Bootstrap variance** (`W:637-663`): mean of $\hat\sigma_\theta^2$ is $12.0$, $11.7$,
  $11.9$ at $n = 2{,}000$, $5{,}000$, $12{,}000$ ($B = 200$, 100 data sets for each
  $n$).
- **Islamic party and women's education, Turkey** (`W:738-761`): 2,629 municipalities;
  $Y$ is the women's high-school completion share minus the men's; $\hat\theta = 0.65$,
  95% bootstrap interval $(-0.62, 2.13)$, $B = 500$.
- **Academic probation and later GPA** (`W:763-782`): 44,362 students;
  $\hat\theta = 0.28$, 95% bootstrap interval $(0.22, 0.32)$.

## 6. Proof roadmap (Section 7), as far as read

- **Proposition 1** (`W:807-1007`), four steps. Step 1 is the asymptotic normality of
  $\hat\gamma$: $\sqrt{\tilde n}(\hat\gamma - \gamma_0) \to_d N(0,\Sigma_\gamma)$ with
  $\Sigma_\gamma = \sigma_\eta^2\Sigma_Z^{-1}$ (`W:809-822`). Then
  $\sqrt{\tilde n}(\hat\beta - \beta_0)$ is written through the differenced design,
  equation (7.1) (`W:824-830`), and handled by a martingale central limit theorem.
- **Theorem 1** (`W:1008-1242`), four steps. With $t_i = 1_{Q_i \ge \tau_0}$ and
  $K_{\hat\delta,i}$ the number of treated units matched to control $i$ (after Abadie and
  Imbens 2016), Step 1 splits $\sqrt{\tilde n}(\hat\theta - \theta_0)$ into four terms
  (`W:1022-1040`): the sampling variation of $\alpha_0(X_i,\eta_i)$ among the treated;
  the error in $\hat\beta$; the weighted errors
  $\{t_i - (1-t_i)K_{\hat\delta,i}\}\epsilon_i$; and the matching bias
  $\sum_i t_i\{\ell(\eta_i) - \ell(\eta_{c(i)})\}$, which does not vanish by itself
  because matching is on $\hat\eta$. Step 3 splits that term as in (7.5)
  (`W:1098-1108`) and uses two-step Taylor expansions. By the independent check, it
  reduces to a term linear in $\sqrt{\tilde n}(\hat\gamma - \gamma_0)$, the source of
  the $\Sigma_\gamma$ term in (B.1); confirm from `W:1110` on before relying on this. The limit of $\tilde n^{-1}\sum K^2$ uses Lemma S.11 of Abadie and Imbens and
  the density ratio $f_1/f_0$ (`W:2301-2318`).
- Full proofs: Appendix A from `W:1243`, Appendix B from `W:1897`.

## 7. Slips in the source

Quote with care around these:

- The nuisance function is $\ell$ in the model and $f$ in several places (`W:186`,
  `W:213`, `W:279`, `W:309`, `W:400`).
- Algorithm 2, step 1, says "Follow Steps 1 to 5 of Algorithm 2"; Algorithm 1 is meant.
- Proposition 1 is stated "Under Assumptions 1 to 5" and Theorem 1 "Under Assumptions 2
  to 6". The proof of Theorem 1 in Appendix B uses Assumption 1 (for example `W:1961`,
  `W:2104`), so the theorem needs it too.
- Section 5.1 says high school was completed "by 2020" (`W:747`); Mukherjee et al. use
  the 2000 census for the same data.
- Section 5.2 says a student is on probation "if and only if $Q > 0$"; Mukherjee et al.
  say "if $Q < 0$, the student is put on academic probation".
- Citation year, not a slip: the paper cites Mukherjee et al. by its 2021 arXiv
  version.

## 8. What a PerfRDD session usually needs from this paper

- It is the heterogeneous-effect sibling of Mukherjee et al.: the effect
  $\alpha_0(X,\eta)$ is left nonparametric, and the target is one average, the ATT, at a
  **fixed** cutoff.
- The estimator is differencing plus matching on $\hat\eta$. Algorithm 1 has no spline
  or bandwidth, and no correction term for $\hat\eta - \eta$ of the kind Mukherjee et
  al. add; the cost of estimating $\gamma_0$ appears in the limit variance (the
  $\Sigma_\gamma$ term of (B.1)).
- The conditions that carry it are homoskedastic errors, compact support, and the
  bounded density ratio of $\eta$ between treated and controls (Assumption 6).
- The variance is by bootstrap, with no validity proof.

For how our paper positions itself against this one, read "Closest prior work" in
`PROJECT_SCOPE.md` and Section 1 of `differing_slopes.tex`. This brief does not restate
our paper, which changes.
