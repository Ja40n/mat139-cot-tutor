<p align="right">
  <strong>English</strong> | <a href="mat139-reviewer-cheat-sheet.md">简体中文</a>
</p>

# UTM MAT137H5 / MAT139H5 Calculus Proofs — Zero-Fallacy Reviewer Cheat Sheet

> Designed for Proof Studio instructors, TAs, and study leads auditing Tab 2 across all **7 built-in proof units (96 problems)** covering **MAT139H5 (Integral Calculus & Infinite Series)** and **MAT137H5 (Limits, Continuity & Differential Calculus)**. Use this sheet to spot subtle mathematical fallacies and textbook-style drift at a glance.

---

## 1. MAT139H5 Integral Proof Mandatory Hypotheses (Darboux / FTC / Improper / Taylor)

| Unit / Theorem | Typical Problem Pattern | **Mandatory Explicit Hypotheses** | Instant-Reject Fallacy Red Lines |
| :--- | :--- | :--- | :--- |
| **1. Darboux Sums & Integrability (`mat139_darboux`)** | Proving integrability of monotone/constant/step functions from definition, or non-integrability of Dirichlet-type functions | 1. **Verify $f$ is bounded on $[a, b]$ first**;<br>2. Darboux $\varepsilon$-criterion: for arbitrary $\varepsilon > 0$, construct an **explicit partition $P$** with $U(f, P) - L(f, P) < \varepsilon$;<br>3. Non-integrability: for an **arbitrary partition $P$**, use density of $\mathbb{Q}$ and $\mathbb{R}\setminus\mathbb{Q}$ to compute $M_i, m_i$ and show $\overline{\int} f \neq \underline{\int} f$ | • Circularly invoking FTC to prove integrability;<br>• Evaluating only uniform right-endpoint Riemann sums instead of upper/lower sums;<br>• Omitting boundedness of $f$ on $[a, b]$. |
| **2. FTC Part 1 & Part 2 (`mat139_ftc_and_inequalities`)** | Differentiating variable-limit integrals, piecewise/absolute-value definite integrals, MVT for Integrals, integral inequalities | 1. **Integrand continuous on closed $[a, b]$** (split at corners, jumps, or singularities first);<br>2. For $\int_{u(x)}^{v(x)} f(t)\,dt$, split at a constant and multiply by Chain Rule factors $v'(x), u'(x)$;<br>3. MVT for Integrals requires EVT ($m, M$ attained) + integral monotonicity + IVT | • Applying $[-1/x]_{-1}^1 = -2$ to $\int_{-1}^1 \frac{dx}{x^2}$ across the singularity at $x = 0$;<br>• Omitting $2x$ in $\frac{d}{dx}\int_0^{x^2}\sin(t^2)\,dt$;<br>• Using integral monotonicity without checking $a < b$. |
| **3. Improper Integrals Type I / II (`mat139_improper_and_taylor`)** | Unbounded intervals, endpoint/interior vertical asymptotes, non-elementary comparison tests | 1. Rewrite explicitly as $\lim_{t\to\infty}$ or one-sided $\lim_{t\to c^{\pm}}$;<br>2. Split at interior singularities (or split $(-\infty, \infty)$) and require **each piece to converge independently**;<br>3. Verify continuity & non-negativity before DCT/LCT; split $\int_0^1 + \int_1^\infty$ when comparing with $1/x^p$ | • Confusing Cauchy Principal Value with convergence (claiming $\int_{-1}^1 \frac{dx}{x} = 0$ by odd symmetry);<br>• Mixing up $p$-integral thresholds: $\int_1^\infty x^{-p}$ needs $p > 1$, while $\int_0^1 x^{-p}$ needs $p < 1$;<br>• Forgetting the separate $p = 1$ ($\ln x$) case. |
| **4. Taylor Lagrange Remainder & Power Series (`mat139_improper_and_taylor`)** | Error-bound proofs, transcendental inequalities, radius & interval of convergence | 1. State $f$ is $(n+1)$-times differentiable on the interval containing $a$ and $x$;<br>2. State $c$ lies strictly between $a$ and $x$ in $R_n(x) = \frac{f^{(n+1)}(c)}{(n+1)!}(x-a)^{n+1}$ and bound $|f^{(n+1)}(c)| \le M$ **uniformly on that interval**;<br>3. After finding radius $R$, **test BOTH endpoints $x = a \pm R$ individually** | • Replacing unknown $c$ with a fixed endpoint $a$ or midpoint;<br>• Writing $n!$ instead of $(n+1)!$;<br>• Reporting $(a - R, a + R)$ without testing endpoints (Ratio/Root Test gives $L = 1$ there). |

---

## 2. MAT139H5 Infinite Series Six-Test Mandatory Hypotheses (`mat139_series`)

| Test | When It Fits | **Mandatory Explicit Hypotheses** | Conclusion |
| :--- | :--- | :--- | :--- |
| **1. Divergence ($n$-th Term) Test** | Terms clearly fail to approach $0$ (e.g., $\frac{n^2}{2n^2+5}$, $(1 + \frac{1}{n})^n$) | None; compute $\lim_{n\to\infty} a_n$ directly | If limit $\neq 0$ or DNE $\Rightarrow$ **diverges**.<br>**Critical trap**: $\lim a_n = 0$ proves **nothing**! |
| **2. Direct Comparison Test (DCT)** | Bounded oscillating numerators ($\sin n, \cos^2 n$) or clean one-sided bounds | **Must state $0 \le a_n \le b_n$** (never omit non-negativity $a_n \ge 0$!) | Larger converges $\Rightarrow$ smaller converges; smaller diverges $\Rightarrow$ larger diverges. |
| **3. Limit Comparison Test (LCT)** | Rational/radical terms, subtracted denominator terms ($\frac{n+1}{n^3-n}$), small-angle $\sin(1/n^2)$ | **Must state $a_n > 0$ and $b_n > 0$ eventually ($n \ge N$)** | Compute $L = \lim \frac{a_n}{b_n}$:<br>• $0 < L < \infty$: same convergence;<br>• $L = 0$ & $\sum b_n$ conv. $\Rightarrow \sum a_n$ conv.;<br>• $L = \infty$ & $\sum b_n$ div. $\Rightarrow \sum a_n$ div. |
| **4. Integral Test** | Integrable terms like $\frac{1}{n(\ln n)^p}$ | Verify **all three** on $[N, \infty)$: **continuous, positive, and decreasing** (typically via $f'(x) < 0$) | $\int_N^\infty f(x)\,dx$ and $\sum a_n$ have the same convergence. |
| **5. Ratio / Root Test** | Factorials $n!$ or exponentials $c^n$ (Ratio); whole $n$-th powers $(\cdot)^n$ (Root) | Ratio: $L = \lim \left|\frac{a_{n+1}}{a_n}\right|$; Root: $L = \lim |a_n|^{1/n}$ | $L < 1$ absolutely convergent; $L > 1$ (or $\infty$) diverges; **$L = 1$ is inconclusive**! |
| **6. Alternating Series Test (AST)** | Alternating sign $(-1)^n$ or $(-1)^{n-1}$ | Write $a_n = (-1)^n b_n$ and verify **all three**: **$b_n > 0$, $\lim b_n = 0$, and $b_n$ eventually decreasing ($b_{n+1} \le b_n$)** | All three hold $\Rightarrow$ **converges** (does not by itself imply absolute convergence). |

### Absolute vs. Conditional Convergence (Two-Step Protocol)
1. **Test $\sum |a_n|$ first**: if it converges $\Rightarrow$ **absolutely convergent** (done — no need to run AST).
2. **If $\sum |a_n|$ diverges**: test the original $\sum a_n$ (usually via AST). If it converges $\Rightarrow$ **conditionally convergent**; otherwise $\Rightarrow$ **divergent**.

---

## 3. MAT137H5 Limits, Continuity & Derivatives Mandatory Hypotheses

| Unit / Theorem | Typical Problem Pattern | **Mandatory Explicit Hypotheses** | Instant-Reject Fallacy Red Lines |
| :--- | :--- | :--- | :--- |
| **1. $\varepsilon$-$\delta$ / $\varepsilon$-$N$ & Squeeze (`mat137_logic_and_limits`)** | Definition-of-limit proofs, sequential DNE, oscillating products, recursive sequences & induction | 1. Strict quantifier order: fix arbitrary $\varepsilon > 0$, choose $\delta = \min\{1, \dots\}$ depending **only on $\varepsilon$** (never on $x$), then prove forward;<br>2. Squeeze requires $x \neq a$ and $-|x| \le x\sin(\dots) \le |x|$ for odd powers;<br>3. Recursive limits require proving bounded + monotone first so **MCT guarantees $\lim a_n$ exists** before solving $L = f(L)$ | • Letting $\delta = \frac{\varepsilon}{|x+3|}$ ($\delta$ depends on $x$);<br>• Splitting $\lim(x^2 \cos\frac{1}{x}) = (\lim x^2)(\lim \cos\frac{1}{x})$ when the second limit DNE;<br>• Solving $L = f(L)$ before proving the limit exists (circular!);<br>• Assuming $P(k)$ holds "for all $k$" in the induction step. |
| **2. Continuity, IVT/EVT, Uniform Continuity & Supremum (`mat137_continuity_and_bounds`)** | Fixed-point existence, positive lower bounds, uniform continuity proofs/counterexamples, $\sup(A+B)$ | 1. IVT/EVT require continuity on a **closed bounded interval $[a, b]$** (handle endpoint $= 0$ cases in IVT);<br>2. Uniform continuity: global $\delta(\varepsilon)$ independent of $x, y$ (use $\frac{\varepsilon}{L+1}$ to guard $L=0$); negation requires explicit $\varepsilon_0$ and sequences $(x_n, y_n)$;<br>3. Supremum requires two steps: **upper bound** + **least upper bound ($\varepsilon$-characterization)** | • Invoking EVT on open $(0, 1)$ or unbounded $\mathbb{R}$;<br>• Claiming "unbounded derivative $\implies$ not uniformly continuous" (false for $\sqrt{x}$ on $[0, 1]$!);<br>• Assuming $\sup A \in A$ (confusing supremum with maximum). |
| **3. Derivatives, Rolle/MVT & L'Hôpital (`mat137_derivatives_and_mvt`)** | Differentiable $\implies$ continuous, unique real root, MVT inequalities, Zero Derivative Theorem, Fermat/L'Hôpital | 1. Rolle/MVT require **continuous on closed $[a, b]$ and differentiable on open $(a, b)$**;<br>2. Unique root splits into **IVT (existence) + Rolle by contradiction (uniqueness)**;<br>3. Handle degenerate $x = y$ in MVT inequalities; Zero Derivative Theorem requires a **connected interval** | • Proving $f'(x) > 0$ alone to claim a unique root (omits existence — counterexample $e^x$);<br>• Claiming $\arctan x + \arctan(1/x) \equiv \frac{\pi}{2}$ across disconnected $\mathbb{R}\setminus\{0\}$;<br>• Concluding the original limit DNE when L'Hôpital's derivative-ratio limit DNE;<br>• Using FTC to prove the Zero Derivative Theorem (circular). |

---

## 4. Top 10 Classic MAT139 Series Fallacies (Instant Reject in Tab 2)

1. **Reversed bound on subtracted denominator** (`ser_core_01`): Writing $\frac{n+1}{n^3 - n} \le \frac{n+1}{n^3}$ — false! Shrinking the denominator enlarges the fraction; pivot to LCT.
2. **Using LCT on oscillating numerators** (`ser_core_02`): Claiming $\lim \frac{(2+\sin n)/(n^2+1)}{1/n^2}$ exists — false! Use DCT with $1 \le 2 + \sin n \le 3$.
3. **Converse of Divergence Test**: Writing "$\lim a_n = 0 \implies \sum a_n$ converges" (harmonic series $\sum 1/n$ is the counterexample).
4. **Reversed comparison for divergence**: Writing $a_n \le 1/n$ to prove divergence — being smaller than a divergent series proves nothing; need $a_n \ge b_n > 0$.
5. **Omitting positivity in DCT/LCT**: Denominators like $n^3 - 2n^2$ are only positive for $n \ge 3$; state $a_n > 0, b_n > 0$ for all $n \ge N$.
6. **Omitting monotonicity in AST** (`ser_core_08` $\frac{n}{n^2+4}$): Only checking $\lim b_n = 0$, or claiming it decreases for all $n \ge 1$ when it actually increases from $n = 1$ to $n = 2$ (use $f'(x) < 0$ for $x \ge 2$).
7. **Skipping the Integral Test hypotheses**: Jumping straight to $\int_2^\infty f(x)\,dx$ without proving continuous, positive, and decreasing.
8. **Hand-waving growth rates** (`ser_core_06`): Writing "$2^n$ grows faster than $n^3$ so it converges" without Ratio/Root Test or an explicit bound.
9. **Misusing $|\sin(1/n^2)| \le 1$**: Gives $\sum 1$ (divergent, useless); replacing $\sin(1/n^2)$ with $1/n^2$ requires LCT + $\lim_{u\to 0}\frac{\sin u}{u} = 1$.
10. **Wrong benchmark for $\frac{\ln n}{n^2}$** (`ser_core_11`): LCT with $1/n^2$ gives limit $\infty$ (inconclusive for convergence); split the power and use $b_n = 1/n^{3/2}$ to get limit $0$.

---

## 5. Checking "Minimal-Edit" Alignment (Preventing Textbook Drift)

Beyond zero fallacies, ask yourself: **"If I were this student, does this chain of thought feel like a 1–2 step surgical repair of my own draft, or did the AI throw my draft in the trash and copy a textbook solution?"**
- If the model discards valid opening intuition (e.g., the student already set up a Darboux partition or spotted the $1/n^2$ benchmark, yet the model switches to an unrelated proof), click **"Reject (Off-Style)"**.
