# Supplement: what to go through with the author

Saved on 2027-01-01 at the author's request: "Store these somewhere. I want to go through this
together with you later, when we go through the document."

**Status: suggestions only.** Nothing here is approved. Go through it with the author, one item at
a time, and change a proof or passage only on their yes. Mark each item below as it is settled.

Places are in the supplement as restructured on 2027-01-01 (manuscript 990627e).

## A. Proofs with a more natural argument

Found by one agent that read Appendices 1 to 5 in full. Part C is its report. Item 1 was also checked
numerically in the main session: the formula matches finite differences to six decimals in six
cases. Items 2 to 6 rest on the agent's own checks, so a proof needs an independent review
(`/proof-review`) before it goes in.

| | Item | Where | Idea | Size |
| --- | --- | --- | --- | --- |
| [ ] | 1. Uniqueness of the optimum | Appendices 3.2, 3.3 | The derivative is a weighted average of the slopes of $\alpha$ and $\lambda$; log-concavity makes the weights lie in $[0,1]$ | local, half a page shorter |
| [ ] | 5. Zero intercept | Appendix 2.13 | Shifting $\eta$ and the intercept together changes nothing; also removes the sign slip | local |
| [ ] | 4. Outcome representer | Appendices 2.4, 5.3 | Partial out $\eta$ within each arm, so the representer is derived, not announced | local; the restricted proof shrinks to about 10 lines |
| [ ] | 6a. Identification, slopes step | Appendix 3.1 | The matrix stays nonsingular near the end of the interval | 15 lines to 5 |
| [ ] | 3. Endpoints and caps | Appendices 4.6, 5.4 | The quantile solves an estimating equation | about 145 lines to 40 |
| [ ] | 6b. Conditions for (A5$'$)(iii) | Appendices 4.6, 4.7 | Moving the coefficient carries mass across the quantile | about 50 lines shorter |
| [ ] | 2. The main expansion | Appendices 2.3 to 2.9, 4.3 | Use $\hat\eta$ as the regressor from the start; the error of $\hat\gamma$ is omitted-variable bias | largest rewrite, about 1.5 pages shorter |
| [ ] | One or two sentences of intuition | seven results | Part C, section 2 | small |

Suggested order: as listed. Item 2 waits until the reading of the Theorem 1 proof is settled (B1).

## B. Passages to rewrite

From five agents that read the whole supplement as newcomers. They did not check the mathematics.
"Checked" means the main session confirmed the point in the source.

- [ ] **B1. Assembly of Theorem 1 (Appendix 2.12).** The first-order expansion, display (8) of the paper,
      is never written out where the proof ends (checked). $\mathcal E_\beta$ and $\mathcal E_T$ are
      defined for the oracle fits and reused for the feasible ones (checked). The sign convention
      switches between $\Upsilon$ and $U_\epsilon'$ (checked).
- [ ] **B2. Lemma D2 (Appendix 4.3).** The hardest passage: three fits appear before the reason for
      having three. A2 would remove part of it.
- [ ] **B3. Opening of Appendix 3.** It lists lemmas. Say the idea first:
      $U_\epsilon'=-p_\epsilon\tau_\epsilon$, so it is enough that $\tau_\epsilon$ crosses zero once, from below.
- [ ] **B4. The taxi appendix (Appendix 6).** Dense paragraphs. $\mathcal J$ is called "the central 99.5%"
      without saying that this holds only at $\epsilon=0.05$ (checked).
- [ ] **B5. The simulations (Appendix 7).** The text recites its tables, and the parts do not follow the order of
      Section 5. Appendix 7.11 starts with results of a different implementation and says so three
      paragraphs later (checked).
- [ ] **B6. Section 5.6 of the paper.** It says the loss is "under 10%" when only the spread of $\eta$ depends on
      $X$; Table S18 has 12.7% in one such case (checked).
- [ ] **B7. Names.** "C1" is a lemma, a proposition, a corollary and a condition. One counter per appendix
      would fix it, but it renumbers results.
- **Leave alone:** the five-step outline, the identification proof apart from A6a, Lemmas B1 to B3, the list of
  four taxi departures, and the plain statements of what is not checked.

## C. The proof report in full

Line numbers refer to the supplement at manuscript 22ab265, before the restructuring
(`git -C manuscript show 22ab265:differing_slopes_supplement.tex`). Names such as `ds-rout` are
the LaTeX labels, which did not change.

I read Sections 2 to 4 and all of Appendices 1 to 5 in the snapshot and edited nothing. Six proofs have a better route. The rest need a sentence or nothing. "Checked" means I worked through the steps and rates under the stated assumptions. It does not mean an independent review.

### 1. Proofs worth changing, most valuable first

**1. Derivative of $\tau_\epsilon$ and the uniqueness results** (Lemma `ds-tau-deriv`, Props. `ds-aligned` and `ds-opposing`; lines 1686-1811, 1943-1974)

*Hard to see now:* the derivative is computed twice. The second form has a boundary term $B_\epsilon$, and the proof then signs three terms separately.

*Better route:* raising the threshold by one unit splits between latent ability and linear predictor, because $\eta_\phi+T_\phi=\phi$.
- Let $W_\phi$ be the distribution function of $w_\phi$, and let $\kappa_\phi(e)=-\partial_\phi W_\phi(e)/w_\phi(e)$. This is the speed at which the quantile of $\eta_\phi$ located at $e$ moves. The matching quantile of $T_\phi$ moves at speed $1-\kappa_\phi$.
- Integration by parts gives
$$\tau_\epsilon'(\phi)=\E_\phi\{\kappa_\phi(\eta_\phi)\alpha'(\eta_\phi)+(1-\kappa_\phi(\eta_\phi))\lambda'(T_\phi)\}.$$
 If $\alpha$ is only continuous and monotone, the first term is $\int\kappa_\phi w_\phi\,d\alpha$.
- Lemma `ds-margin`(i) is $\kappa_\phi\ge0$, and (ii) is $\kappa_\phi\le1$. So $\tau_\epsilon'$ is a weighted average of two nonnegative slopes.
- Strictness: if $\log g$ is strictly concave, $\kappa_\phi>0$ inside the window, which gives (U3a). Always $\kappa_\phi(l_0)=\kappa_\phi(u_0)=0$, which gives (U3b) and is all the hard trim does.
- Untrimmed Gaussian case: $\kappa=\sigma_\eta^2/(\sigma_\eta^2+\sigma_T^2)$.
- Trimmed with Gaussian $T$: $\E_\phi\kappa_\phi=\Var_\phi(\eta_\phi)/\sigma_T^2$. The bimodal counterexample is then "$\E\kappa=1.121>1$".
- Opposing case with log-concave $f_\eta$: $\tau_\epsilon'\ge\alpha_{\min}\E\kappa-L_\lambda(1-\E\kappa)$, which is sharper than the present bound.

*Assumptions:* those of Prop. `ds-aligned`; $f_\eta'$ is no longer needed. Keep form \eqref{eq:ds-formA}, which covers the Gaussian corollary and the present opposing bound (no shape condition on $f_\eta$).
*Length:* about half a page shorter.
*Elsewhere:* the text at 1745-1754, 1937-1941 and 2017-2035, and the $C_\alpha,C_\lambda,B_\epsilon$ columns of Table `ds-id-checks`.
*Status:* checked. The formula matches finite differences to five decimals in an aligned and a bimodal design. Confidence high.

**2. The expansion is proved twice, oracle then feasible** (Steps 1 to 3a, Lemmas `ds-remainders` and `ds-outcome`(d),(e); lines 393-1088, 2408-2593)

*Hard to see now:* oracle fits are expanded first. Then the feasible fit is compared with the oracle fit through an intermediate $\hat\theta^S$. But \eqref{eq:ds-readable-feasible} already starts from the feasible fit, so \eqref{eq:ds-readable-oracle} and remainders (b), (c), (e) are not needed.

*Better route:* treat $\hat\eta$ as the regressor. Since $\eta=\hat\eta+\tilde X^\top\delta$,
$$Y=\{D\alpha+b\}(\hat\eta)+X^\top\beta_1+DX^\top\beta_2+\xi\,\tilde X^\top\delta+R_Y+O(\|\tilde X\|^2\|\delta\|^2).$$
This is a correct partially linear model with one small omitted regressor, $\xi\tilde X^\top\delta$. Omitted-variable bias read through the representer gives
$$L_{\mathrm{out}}(\hat m-m)=P_\beta[r_{\mathrm{out}}R_Y]+\E[r_{\mathrm{out}}\xi\tilde X^\top]\delta+L_{\mathrm{out}}(\bar m_K-m)+\op(n^{-1/2}).$$
- With $\hat v=\hat\Sigma_K^{-1}\ell_K$, one fact handles the noise and $\delta$ terms: $P_\beta(\hat S\hat v^\top\hat z-r_{\mathrm{out}})^2\to_p0$.
- The spline error costs $\Op(K^{-1}n^{-1/2})$.
- Units crossing the ends of $\mathcal J$ cost $\Op(K^{-2}n^{-1/2})$ through the spline error, and otherwise contribute only noise. So part (d) is no longer needed for the theorem.

*Assumptions:* unchanged.
*Length:* roughly 1.5 pages shorter. The result would parallel Lemma `ds-dens-block`, with $\delta=0$ as the oracle case.
*Elsewhere:* the five-step outline, proof map, symbol table, Prop. `ds-restricted` (simpler), the remark at 3283-3287 and the Appendix 7 table that checks (d). Keep (a)-(c), and from `ds-remainders` keep (a), (f) and the Gram, $\bar\theta_K$ and $e_K$ bounds of (d). This is the largest rewrite.
*Status:* rates checked. In a two-covariate simulation with estimated membership and $K=12$ fixed, the scaled remainder fell from 0.21 to 0.09 as $n$ went from 4,000 to 64,000, against a total of about 1.3. Confidence high on the mathematics; the restructuring is a judgment call.

**3. Endpoint quantiles and same-fold caps** (Lemma `prelim-boundary`, 2925-3009; Lemma `ds-eval-cap`, 3626-3774)

*Hard to see now:* a Bahadur representation is re-proved uniformly in $a$ through Ghosh's lemma, then recentred. The caps repeat this with a signed count of crossing units.

*Better route:* treat the quantile as a Z-estimator.
- Half-spaces form a Donsker class, so
$$O(n^{-1})=\hat G_{\hat\gamma}(\hat q)-p=(P_T-P)\ind(T\le q_p)+\{G_{\hat\gamma}(\hat q)-p\}+\op(n^{-1/2}).$$
- The last brace is $g(q_p)\{(\hat q-q_p)-m_p^\top\delta\}$ plus smaller terms. Solve for $\hat q$.
- Lemma `ds-eval` stays true when $\hat l,\hat u$ use the evaluation fold, because windows are also a Donsker class.
- Apply the quantile result to $\eta_\delta$: $\hat q_p^\eta-q_p^\eta=P_U\zeta_p^\eta-e_1^\top\delta+\op(n^{-1/2})$. Substituting it reproduces $\mathcal W_l$ and $\mathcal W_u$.

*Assumptions:* (A5$'$)(iii) as is; (C1), (C2) and $f_\eta>0$ at a binding cap. Keep the short argument that a non-binding cap is consistent.
*Length:* about 55 lines to 15, and about 90 to 25.
*Elsewhere:* cite van der Vaart, Ch. 19; the Bahadur, Kiefer and Ghosh citations become optional.
*Status:* derivation checked, no simulation. Confidence high.

**4. Outcome representer, full and restricted** (Lemmas `ds-rout`, 555-607; `ds-restricted-rout`, 3412-3492)

*Hard to see now:* $r_{\mathrm{out}}$ is announced, then verified, twice.

*Better route:* partial out $\eta$ within each arm (Robinson).
- Write $w_d+X^\top k_d=\tilde w_d(\eta)+(X-\mu^{(d)})^\top k_d$. The two parts are orthogonal, with squared norms $\E[S\pi^{(d)}\tilde w_d^2]$ and $k_d^\top\Gamma^{(d)}k_d$. Lemma `ds-gram` already uses this split.
- In these coordinates,
$$L_{\mathrm{out}}(f)=\sum_d(2d-1)\{\E[I_0g(\phi_\epsilon^*-\eta)\tilde w_d]+(\ell_2-\bar\mu^{(d)})^\top k_d\}.$$
- The first part gives the inverse-probability weight $I_0g/\pi^{(d)}$. The second gives $\omega^{(d)}=(2d-1)(\Gamma^{(d)})^{-1}(\ell_2-\bar\mu^{(d)})$.
- In the restricted case only the allowed set of $(k_0,k_1)$ shrinks. Solve $\sum_dk_d^\top\Gamma^{(d)}\omega^{(d)}=\sum_d(2d-1)(\ell_2-\bar\mu^{(d)})^\top k_d$ over that set. Existence and uniqueness are immediate, and \eqref{eq:ds-restricted-system} drops out.

*Assumptions:* same.
*Length:* `ds-rout` is unchanged; the restricted proof shrinks to about 10 lines.
*Elsewhere:* put the split just before `ds-gram` and cite it three times.
*Status:* checked algebraically and numerically, full and restricted. Confidence very high.

**5. Zero intercept of $\bar A$** (1263-1313)

*Hard to see now:* five terms are computed and cancel. The reason comes afterwards, marked "formally".

*Better route:* make the invariance the proof. Let
$$\Phi(t_1,\ldots,t_5)=\int_{l_0-t_4}^{u_0-t_5}\tilde\alpha(e+t_1)^\top h(\phi_\epsilon^*-e-t_2)f_\eta(e+t_3)\,de.$$
- With all $t_j=t$, substituting $e+t\to e$ shows $\Phi$ is constant, so its partial derivatives sum to zero.
- In order, they are $e_1^\top A_{\mathrm{out}}$ (Riesz identity at $\xi$), $e_1^\top A_T$, $-e_1^\top A_U$, $B_l$ and $-B_u$. Their sum is $-e_1^\top\bar A$.
- By-product: $A_U=-e_1\int_{l_0}^{u_0}Ff_\eta'=-e_1\E[F^*(\eta)f_\eta'(\eta)/f_\eta(\eta)]$, a covariance with the location score. Lemma `ds-eval` then needs no integration by parts.

*Assumptions:* same.
*Length:* slightly shorter. The capped version (3839-3846) becomes "the caps shift by $-t$ too".
*Status:* checked; the $A_{\mathrm{out}}$ identity also holds numerically. Confidence very high.

**6. Two smaller ones**

*(a) Identification, slopes step (1548-1564).* The nested half-space argument can go. For almost every $e$, the quadratic form of $M_1(e)$ at $(w_1(e),k_1)$ is zero. $M_1$ is continuous because $T$ has a density, and $M_1(\overline e)$ is nonsingular. So $M_1(e)$ is nonsingular for $e$ just below $\overline e$, and $k_1=0$. The untreated arm is the same. This is the device of Lemma `ds-gram`. About 15 lines become 5. Checked, confidence very high.

*(b) Sufficient conditions for (A5$'$)(iii)* (paragraph after (A5$'$); Lemmas `ds-quantile-suff` and `ds-columns`, 2782-2900; `ds-a4`(b)). One fact covers them: if $(a,t)\mapsto h_a(t)$ is continuous near $(\gamma,q_p)$, then $\partial_aG_a(q)=-h_a(q)$.
- Reading: moving the coefficient by $\delta$ carries mass across level $q$ at rate $h_a(q)^\top\delta$.
- Proof: for smooth $k$, $\partial_a\E k(a^\top\tilde X)=\E\{k'(a^\top\tilde X)\tilde X\}=\int k'h_a$; let $k$ tend to the indicator.
- `ds-a4`(a) already gives continuity of $h_a$, so `ds-quantile-suff` can be deleted. `ds-columns` reduces to dominated convergence for $h_a$.
- Saves about 50 lines. References at 227, 2146-2152, 2200 and 3326 change. Checked, confidence high.

If the author wants only low-risk changes, take 1, 4, 5 and 6(a). They are local and alter no main statement.

### 2. Right route, one or two sentences missing

- **`ds-dens-bias` and `ds-remainders`(a):** the bias of an averaged functional is the product of two approximation errors, one for the function and one for the representer. That is why it beats the pointwise rate.
- **`ds-dens-block`:** given $\hat\gamma$, this is an ordinary density fit for the wrong variable $T_\delta$. It is noise around $h_\delta$, plus the move from $h$ to $h_\delta$.
- **`ds-index-suff`:** conservation of mass. Each unit moves by $\tilde X^\top\delta$, so the density changes by minus the derivative of the flow $h_{\tilde X}\delta$.
- **`ds-gram`:** say first that this is the law of total variance given $(\eta,D)$. Overlap controls the mean part, and covariate variation controls the slope part.
- **Corollary `ds-rotation`(i):** open with "$\psi_U$ depends on $\eta$, $\psi_T$ on $X$, $\psi_\gamma$ on products $X\eta$, and $\psi_\beta$ is regression noise".
- **Theorem, before Step 1:** move the main idea of Remark `ds-pathwise` here. Each influence function is the derivative of $U_\epsilon'(\phi_\epsilon^*)$ when one piece of the law moves, so the reader knows the answer before the expansion.
- **Prop. `ds-pseudo`:** least squares still converges to the projection. The long bounds only show that using $\hat\eta$ does not disturb its normal equations.

### 3. Leave as they are

- `ds-shift`: same span, same fit.
- `ds-arm`: block-diagonal design.
- `ds-dens-mean`: a two-line projection identity.
- `ds-weighted-consistency`: standard variance plus bias.
- `ds-rep`: already the marginal-unit argument.
- `ds-margin`: the likelihood-ratio order is the right tool.
- `ds-unique`, `ds-common`, `ds-gauss`: short specializations.
- `ds-untrimmed`, `ds-eps`: total expectation, then the implicit function theorem.
- Prop. `ds-consistency`: standard three-term split.
- Theorem Step 5, Corollary `ds-rotation`(ii), near-maximizers and spline-size selection: direct.
- `ds-restricted-id`, `ds-restricted`, `ds-capped`, `ds-taxi`: bookkeeping that shrinks if items 2 to 5 are adopted.

### 4. Errors

- **Lines 1311-1313, sign slip, harmless because the value is zero.** The text calls $-e_1^\top\bar A$ the directional derivative of the population utility function. In the paper's signs, $\hat U_\epsilon'(\phi_\epsilon^*)$ contains $+\bar A^\top\delta$. So $+e_1^\top\bar A$ is the derivative of $U_\epsilon'(\phi_\epsilon^*)$, and $-e_1^\top\bar A$ belongs to $\Upsilon=-U_\epsilon'$. It is also the derivative of the utility's derivative, not of the utility.
- I found no other mathematical error. I recomputed the opposing example's zeros ($-2.471,-0.963,3.972$) and the bimodal slope $\tau_\epsilon'(0)=-0.121$, and both match the text. I did not check the second-order bias formula in Remark `ds-bias`.

Scripts: `supplement_20270101/check_uniqueness_formula.py` (item 1 and the examples) and `supplement_20270101/check_expansion_representer_intercept.py` (items 2, 4 and 5).
