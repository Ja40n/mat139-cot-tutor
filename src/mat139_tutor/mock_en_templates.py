from __future__ import annotations

EN_STRATEGY_LABELS: dict[str, str] = {
    "single_point_refinement_induction": "Single-Point Partition Refinement & Induction",
    "darboux_criterion": "Darboux ε-Criterion (U(f,P) - L(f,P) < ε)",
    "darboux_integrability": "Darboux Upper/Lower Sums & Integrability Criterion",
    "ftc_part1": "FTC Part 1 + Chain Rule",
    "ftc_part2": "FTC Part 2 (Piecewise Continuity Check)",
    "ftc_antiderivative": "Fundamental Theorem of Calculus (FTC I / II)",
    "mvt_for_integrals": "Mean Value Theorem for Integrals (EVT + IVT)",
    "integral_inequality": "Integral Monotonicity & Inequality Bounds",
    "improper_limit_def": "Improper Integral Limit Definition & Splitting",
    "improper_dct_lct": "Improper Comparison Tests (DCT / LCT)",
    "taylor_error_bound": "Taylor Lagrange Remainder Error Bound",
    "power_series_endpoints": "Power Series Radius + Endpoint Checks",
    "epsilon_delta": "ε-δ Definition & Quantifier Bounding",
    "sequential_dne": "Sequential Criterion for Nonexistence of Limits",
    "squeeze_theorem": "Squeeze Theorem",
    "mct_and_induction": "Mathematical Induction & Monotone Convergence (MCT)",
    "continuity_ivt_evt": "Continuity, IVT/EVT & Uniform Continuity",
    "mvt_rolle": "Rolle's Theorem & Mean Value Theorem (MVT)",
    "ivt_plus_rolle": "IVT (Existence) + Rolle (Uniqueness)",
    "diff_implies_cont": "Difference Quotient & Differentiability Implies Continuity",
    "fermat_and_lhopital_guard": "Fermat's Theorem & L'Hopital Hypothesis Check",
    "supremum_card": "Two-Step Supremum Proof (Upper Bound + ε-Characterization)",
    "limit_comparison": "Limit Comparison Test (LCT)",
    "direct_comparison": "Direct Comparison Test (DCT)",
    "alternating_series": "Alternating Series Test (AST)",
    "ratio_test": "Ratio Test",
    "root_test": "Root Test",
    "integral_test": "Integral Test",
    "divergence_test": "Divergence Test (nth-Term Test)",
}

EN_REPAIRS: dict[str, str] = {
    "darboux_integrability": (
        "Step 1 (Keep your intuition): You aimed directly at comparing upper sums $U(f, P)$ and lower sums $L(f, P)$.\n"
        "Step 2 (Minimal edit): First state explicitly that $f$ is bounded on $[a, b]$, then for arbitrary $\\varepsilon > 0$ construct an explicit partition $P$ with $U(f, P) - L(f, P) < \\varepsilon$ (or use refinement / density across every partition $P$).\n"
        "Step 3: Conclude Darboux integrability (or non-integrability) and the integral value rigorously."
    ),
    "ftc_antiderivative": (
        "Step 1 (Keep your intuition): You recognized this as a Fundamental Theorem of Calculus (FTC I / II) proof.\n"
        "Step 2 (Minimal edit): Explicitly verify continuity of the integrand on the interval first (splitting at singularities or corners), and include the Chain Rule factor when differentiating variable limits.\n"
        "Step 3: Complete the derivative or piecewise definite integral derivation cleanly."
    ),
    "integral_inequality": (
        "Step 1 (Keep your intuition): You spotted the comparison, symmetry, or integration-by-parts structure.\n"
        "Step 2 (Minimal edit): Explicitly state $a < b$, continuity/non-negativity, and the key bridge (EVT + IVT for MVT for Integrals, $-|f| \\le f \\le |f|$, or a non-negative quadratic for Cauchy-Schwarz).\n"
        "Step 3: Complete the inequality or reduction formula step by step."
    ),
    "improper_integral": (
        "Step 1 (Keep your intuition): You identified the convergence behavior and singularity location.\n"
        "Step 2 (Minimal edit): Rewrite using explicit limits ($\\lim_{t\\to\\infty}$ or $\\lim_{t\\to c^{\\pm}}$), split interior singularities into two independent integrals, and verify continuity/non-negativity before comparing with $p$-integrals.\n"
        "Step 3: Evaluate the limits or cite the matching $p$-integral threshold ($p > 1$ at $\\infty$; $p < 1$ at $0^+$)."
    ),
    "taylor_remainder": (
        "Step 1 (Keep your intuition): You targeted Taylor error estimation or the power-series Ratio/Root Test.\n"
        "Step 2 (Minimal edit): State that the Lagrange point $c$ lies strictly between $a$ and $x$ and uniformly bound $|f^{(n+1)}(c)| \\le M$; for power series, substitute BOTH endpoints $x = a \\pm R$ separately.\n"
        "Step 3: Conclude the error bound or exact closed/open interval of convergence."
    ),
    "epsilon_delta": (
        "Step 1 (Keep your intuition): You already found the algebraic relation between $|f(x) - L|$ and $|x - a|$.\n"
        "Step 2 (Minimal edit): Obey quantifier order: let $\\varepsilon > 0$ be arbitrary first, choose $\\delta = \\min\\{1, \\dots\\}$ depending ONLY on $\\varepsilon$ (never on $x$), and verify the forward implication (or apply Squeeze with $|x|$).\n"
        "Step 3: Deduce $|f(x) - L| < \\varepsilon$ cleanly from $0 < |x - a| < \\delta$."
    ),
    "continuity_ivt_evt": (
        "Step 1 (Keep your intuition): You identified continuity, IVT/EVT, uniform continuity, or supremum characterization as the core tool.\n"
        "Step 2 (Minimal edit): Verify continuity on a closed bounded interval and check boundary equalities; keep $\\delta(\\varepsilon)$ independent of $x, y$ (or give explicit $\\varepsilon_0, x_n, y_n$); for $\\sup$, prove BOTH upper bound and $\\varepsilon$-least upper bound.\n"
        "Step 3: Assemble the verified steps to conclude."
    ),
    "mvt_rolle": (
        "Step 1 (Keep your intuition): You connected derivatives and Rolle/MVT to root uniqueness or inequalities.\n"
        "Step 2 (Minimal edit): Explicitly verify continuity on $[a, b]$ and differentiability on $(a, b)$; split unique roots into IVT (existence) + Rolle (uniqueness); handle $x = y$ separately; check interval connectivity for zero derivative.\n"
        "Step 3: Combine all cases to complete the proof."
    ),
    "induction_and_sequence": (
        "Step 1 (Keep your intuition): You recognized mathematical induction or the Monotone Convergence Theorem (MCT).\n"
        "Step 2 (Minimal edit): Check the exact base case $n_0$ and fix an arbitrary $k \\ge n_0$ in the inductive step; for recursive sequences, prove boundedness and monotonicity BEFORE invoking MCT and solving $L = f(L)$.\n"
        "Step 3: Reject invalid roots using sequence bounds and conclude."
    ),
    "dct_oscillation": (
        "Step 1 (Keep your intuition): You noticed the denominator behaves like a $p$-series.\n"
        "Step 2 (Minimal edit): Because $\\sin n$ or $\\cos^2 n$ oscillates without a limit, LCT fails—switch to Direct Comparison (DCT), state positivity, and write $0 < a_n \\le C/n^p$.\n"
        "Step 3: Cite the convergent $p$-series and DCT to conclude convergence."
    ),
    "dct_lower_bound": (
        "Step 1 (Keep your intuition): You noticed the terms behave like the divergent harmonic series $1/n$.\n"
        "Step 2 (Minimal edit): To prove divergence via DCT, build a positive lower bound ($a_n > 1/n > 0$ from $0 < \\sqrt{n^2 - 1} < n$) instead of an upper bound.\n"
        "Step 3: Cite divergence of $\\sum 1/n$ and DCT to conclude divergence."
    ),
    "ratio": (
        "Step 1 (Keep your intuition): You spotted competing factorial/exponential factors.\n"
        "Step 2 (Minimal edit): Apply the Ratio Test explicitly by checking $a_n \\neq 0$ and computing $L = \\lim |a_{n+1}/a_n|$.\n"
        "Step 3: Compare $L$ strictly against $1$ to conclude convergence ($L < 1$) or divergence ($L > 1$)."
    ),
    "integral": (
        "Step 1 (Keep your intuition): You connected the term to an elementary improper integral.\n"
        "Step 2 (Minimal edit): Verify all three Integral Test hypotheses on $[2, \\infty)$: continuous, positive, and decreasing ($f'(x) < 0$).\n"
        "Step 3: Evaluate the improper integral via limit and conclude by the Integral Test."
    ),
    "ast": (
        "Step 1 (Keep your intuition): You identified the alternating $(-1)^n$ sign and checked $\\lim b_n = 0$.\n"
        "Step 2 (Minimal edit): Complete all three AST hypotheses by proving $b_n > 0$ and eventual monotonicity (e.g., $f'(x) < 0$ for $x > N$).\n"
        "Step 3: Conclude convergence by the Alternating Series Test."
    ),
    "divergence": (
        "Step 1 (Keep your intuition): You inspected the limit of the $n$th term first.\n"
        "Step 2 (Minimal edit): Since $\\lim_{n\\to\\infty} a_n \\neq 0$, invoke the Divergence Test ($n$th-Term Test) directly—no other test is needed."
    ),
    "root": (
        "Step 1 (Keep your intuition): You spotted the whole-term $n$th power structure.\n"
        "Step 2 (Minimal edit): Apply the Root Test directly by computing $L = \\lim |a_n|^{1/n} < 1$ to strip the $n$th power cleanly."
    ),
    "lct": (
        "Step 1 (Keep your intuition): You identified the dominant $p$-series benchmark $b_n$.\n"
        "Step 2 (Minimal edit): Instead of forcing a reversed direct inequality around a subtracted denominator term, state $a_n > 0, b_n > 0$ and apply the Limit Comparison Test (LCT).\n"
        "Step 3: Show $\\lim a_n / b_n \\in (0, \\infty)$ and cite the benchmark $p$-series."
    ),
}

EN_DIFF_TEMPLATES: dict[str, dict[str, str]] = {
    "darboux_integrability": {
        "patch_id": "patch_darboux_criterion",
        "trigger_when": "When proving Darboux integrability, non-integrability, or upper/lower sum bounds from definition",
        "avoid_habit": "Jumping to FTC or using only one uniform Riemann sum instead of controlling $U(f, P) - L(f, P)$",
        "do_instead": "Confirm $f$ is bounded on $[a, b]$, then exhibit a partition $P$ with $U(f, P) - L(f, P) < \\varepsilon$ (or bound every partition $P$ via density/refinement)",
        "student_seg": "Skipped boundedness or partition construction and appealed informally to area/FTC",
        "master_seg": "Construct an explicit partition $P$ satisfying the Darboux criterion $U(f, P) - L(f, P) < \\varepsilon$",
        "rationale": "Darboux proofs must control upper and lower sums via explicit partitions without circularly invoking FTC",
        "cloze": "To prove a bounded function $f$ is Darboux integrable on $[a, b]$ via the $\\varepsilon$-criterion, what inequality must your partition $P$ satisfy?",
        "concept": "Darboux criterion: partition P with U(f, P) - L(f, P) < epsilon",
    },
    "ftc_antiderivative": {
        "patch_id": "patch_ftc_hypotheses",
        "trigger_when": "When differentiating variable-limit integrals (FTC I) or evaluating definite integrals (FTC II)",
        "avoid_habit": "Skipping the continuity check on $[a, b]$ or dropping the Chain Rule factor on variable limits",
        "do_instead": "Verify continuity on the interval first (splitting at corners/singularities) and multiply by the Chain Rule derivative on variable limits",
        "student_seg": "Skipped integrand continuity verification or omitted the Chain Rule factor",
        "master_seg": "Verify integrand continuity first, then apply FTC I + Chain Rule (or split for FTC II)",
        "rationale": "Continuity is a mandatory hypothesis of FTC I/II, and missing the Chain Rule factor is the #1 FTC I mistake",
        "cloze": "What mandatory hypothesis on the integrand must be verified before applying FTC Part 1 or Part 2?",
        "concept": "Continuity of the integrand on the interval (FTC) and Chain Rule factor",
    },
    "integral_inequality": {
        "patch_id": "patch_integral_inequality_bridge",
        "trigger_when": "When proving MVT for Integrals, comparison/triangle bounds, symmetry identities, or Cauchy-Schwarz",
        "avoid_habit": "Ignoring $a < b$, non-negativity of weights, or skipping the intermediate construction",
        "do_instead": "Verify $a < b$ and continuity/non-negativity, then build the bridge (EVT+IVT, $-|f| \\le f \\le |f|$, or a non-negative quadratic)",
        "student_seg": "Jumped straight to the integral inequality without verifying sign/orientation or intermediate bridge",
        "master_seg": "Verify $a < b$ and continuity/non-negativity, then write the explicit EVT+IVT or quadratic bridge",
        "rationale": "Integral inequalities depend critically on interval orientation, sign hypotheses, and an explicit theorem bridge",
        "cloze": "Which core hypotheses and theorem bridges power integral inequalities and MVT for Integrals?",
        "concept": "Continuity, non-negativity, monotonicity with a < b, and EVT/IVT or quadratic discriminant",
    },
    "improper_integral": {
        "patch_id": "patch_improper_limit_and_split",
        "trigger_when": "When testing convergence of Type I (infinite limit) or Type II (unbounded singularity) improper integrals",
        "avoid_habit": "Plugging $\\infty$ directly, canceling odd singularities by symmetry (Cauchy principal value), or ignoring a $0^+$ singularity",
        "do_instead": "Rewrite via explicit limits, split interior singularities into independent pieces, and check continuity/non-negativity before improper DCT/LCT",
        "student_seg": "Omitted explicit limits or applied FTC/symmetry directly across an interior singularity",
        "master_seg": "Split at the singularity into independent one-sided limits, or compare positive continuous integrands with a $p$-integral",
        "rationale": "Improper convergence requires each piece to converge independently—never confuse it with Cauchy Principal Value",
        "cloze": "Why can't you use FTC or odd-function symmetry directly across an interior singularity, and what must you do instead?",
        "concept": "Split at the singularity into two independent improper integrals and evaluate each one-sided limit",
    },
    "taylor_remainder": {
        "patch_id": "patch_taylor_lagrange_and_endpoints",
        "trigger_when": "When proving Taylor error bounds via Lagrange remainder or finding a power-series interval of convergence",
        "avoid_habit": "Plugging $c = a$ into $R_n(x)$ or skipping the two endpoints after finding radius $R$",
        "do_instead": "State $c$ lies strictly between $a$ and $x$ and bound $|f^{(n+1)}(c)| \\le M$ uniformly; for power series, test both endpoints $x = a \\pm R$ separately",
        "student_seg": "Fixed $c$ to a single point or omitted power-series endpoint checks",
        "master_seg": "Uniformly bound $|f^{(n+1)}(c)|$ on the interval between $a$ and $x$ (or test both endpoints individually)",
        "rationale": "The Lagrange point $c$ is unknown, and the Ratio/Root Test is always inconclusive ($L = 1$) at both endpoints",
        "cloze": "How must you handle the unknown point $c$ in Lagrange's remainder (or the endpoints of a power series after finding $R$)?",
        "concept": "Uniformly bound |f^{(n+1)}(c)| on the interval; test both power series endpoints separately",
    },
    "epsilon_delta": {
        "patch_id": "patch_epsilon_delta_quantifier",
        "trigger_when": "When proving limits from $\\varepsilon$-$\\delta$ / $\\varepsilon$-$N$ definitions or handling oscillatory products",
        "avoid_habit": "Presenting reverse scratchwork, letting $\\delta$ depend on $x$, or splitting a nonexistent limit product",
        "do_instead": "Obey quantifier order: arbitrary $\\varepsilon > 0 \\to \\delta = \\min\\{1, \\varepsilon/M\\}$ independent of $x \\to$ forward proof (or Squeeze Theorem with $|x|$)",
        "student_seg": "Let $\\delta$ depend on $x$ or wrote the derivation backwards",
        "master_seg": "Clamp $|x - a| < 1$ to bound the extra factor by a constant $M$, then set $\\delta = \\min\\{1, \\varepsilon/M\\}$",
        "rationale": "Quantifier order requires $\\delta$ to be chosen before $x$, so $\\delta$ can depend only on $\\varepsilon$",
        "cloze": "In a nonlinear $\\varepsilon$-$\\delta$ proof, why is $\\delta = \\varepsilon/|x+3|$ illegal and what trick fixes it?",
        "concept": "delta cannot depend on x; clamp |x-a| < 1 to bound by constant M and take delta = min{1, epsilon/M}",
    },
    "continuity_ivt_evt": {
        "patch_id": "patch_continuity_ivt_evt_sup",
        "trigger_when": "When applying IVT/EVT, proving/disproving uniform continuity, or proving supremum identities",
        "avoid_habit": "Forgetting closed-interval continuity, letting uniform $\\delta$ depend on $x$, or assuming $\\sup A \\in A$",
        "do_instead": "Verify closed-interval continuity and boundary equalities; pick global $\\delta(\\varepsilon)$ (or witnesses $(x_n, y_n)$); prove upper bound + $\\varepsilon$-least upper bound",
        "student_seg": "Skipped closed-interval continuity or assumed $\\sup A$ is attained inside $A$",
        "master_seg": "Verify closed-interval hypotheses and boundary cases, then use global $\\delta(\\varepsilon)$ or $\\varepsilon$-characterization",
        "rationale": "IVT/EVT depend on closed bounded intervals, and uniform continuity / supremum depend on strict quantifier order",
        "cloze": "What mandatory hypothesis or two-step structure cannot be skipped in IVT/EVT, uniform continuity, or supremum proofs?",
        "concept": "Closed bounded interval continuity, global delta(epsilon) independent of x, and upper bound + least upper bound",
    },
    "mvt_rolle": {
        "patch_id": "patch_mvt_rolle_hypotheses",
        "trigger_when": "When using Rolle/MVT for unique roots, global inequalities, or zero-derivative identities",
        "avoid_habit": "Using only $f' > 0$ for unique roots (forgetting IVT), skipping $x = y$, or crossing disconnected domains",
        "do_instead": "Verify continuous on $[a, b]$ and differentiable on $(a, b)$; split unique roots into IVT + Rolle; handle $x = y$ and each connected component separately",
        "student_seg": "Omitted closed-continuous/open-differentiable hypotheses, existence step, or degenerate $x = y$",
        "master_seg": "Check Rolle/MVT hypotheses and split into IVT (existence) + Rolle (uniqueness) or per-component zero derivative",
        "rationale": "Rolle/MVT require non-degenerate connected intervals, and strict monotonicity alone never proves existence",
        "cloze": "Which two separate steps are mandatory when proving an equation has 'exactly one real root'?",
        "concept": "IVT for existence (at least one root) plus Rolle's Theorem contradiction for uniqueness (at most one root)",
    },
    "induction_and_sequence": {
        "patch_id": "patch_induction_mct_order",
        "trigger_when": "When proving $n \\ge n_0$ inequalities by induction or finding limits of recursive sequences via MCT",
        "avoid_habit": "Using the wrong base case $n_0$, assuming $P(k)$ for all $k$, or solving $L = f(L)$ before proving convergence",
        "do_instead": "Verify base case $n_0$ and arbitrary $k \\ge n_0$; for recurrences, prove boundedness and monotonicity first so MCT guarantees $L$ exists",
        "student_seg": "Assumed $L = \\lim a_n$ existed before proving boundedness and monotonicity (or used wrong base case)",
        "master_seg": "Prove boundedness and monotonicity first to invoke MCT, then solve $L = f(L)$ and reject invalid roots",
        "rationale": "Solving $L = f(L)$ before proving convergence is circular reasoning",
        "cloze": "For a recursive sequence, why must you invoke the Monotone Convergence Theorem (MCT) BEFORE taking limits on both sides?",
        "concept": "Prove boundedness and monotonicity so MCT guarantees the limit exists, avoiding circular reasoning",
    },
    "dct_oscillation": {
        "patch_id": "patch_dct_oscillation",
        "trigger_when": "When a series numerator contains bounded oscillating terms like $\\sin n$ or $\\cos^2 n$",
        "avoid_habit": "Applying the Limit Comparison Test (where the ratio limit does not exist)",
        "do_instead": "Switch to Direct Comparison (DCT): verify positivity and bound $0 < a_n \\le C/n^p$",
        "student_seg": "Attempted LCT with $\\lim (2 + \\sin n)$ or omitted non-negativity",
        "master_seg": "Use $-1 \\le \\sin n \\le 1$ to establish $0 < a_n \\le C/n^p$ and conclude by DCT",
        "rationale": "Oscillatory numerators lack limits, making LCT invalid while DCT handles them cleanly",
        "cloze": "Why does LCT fail on $\\sum \\frac{2 + \\sin n}{n^2 + 1}$, and which test should you use instead?",
        "concept": "Direct Comparison Test (DCT) with positivity and bounded upper estimate",
    },
    "dct_lower_bound": {
        "patch_id": "patch_dct_lower_bound",
        "trigger_when": "When proving a positive series diverges by comparison with the harmonic or divergent $p$-series",
        "avoid_habit": "Building an upper bound or writing informally 'denominator looks like $n$'",
        "do_instead": "Construct an explicit positive lower bound $a_n > 1/n > 0$ and cite harmonic divergence via DCT",
        "student_seg": "Wrote the inequality in the wrong direction or argued informally without a bound",
        "master_seg": "Prove $0 < \\sqrt{n^2 - 1} < n \\implies a_n > 1/n > 0$ and invoke DCT with harmonic divergence",
        "rationale": "Proving divergence via DCT requires bounding BELOW by a positive divergent series",
        "cloze": "To prove a positive series diverges via Direct Comparison (DCT), do you need an upper bound or a lower bound?",
        "concept": "Direct Comparison Test (DCT) lower bound a_n >= b_n > 0 against a divergent series",
    },
    "ratio": {
        "patch_id": "patch_ratio_factorial",
        "trigger_when": "When series terms combine factorials $n!$ and exponentials $c^n$",
        "avoid_habit": "Hand-waving growth rates or forcing awkward comparisons with $p$-series",
        "do_instead": "Check $a_n \\neq 0$, compute $L = \\lim |a_{n+1}/a_n|$, and compare strictly against $1$",
        "student_seg": "Hand-waved 'factorial grows faster' without applying a convergence test",
        "master_seg": "Apply the Ratio Test, cancel $(n+1)!/n! = n + 1$, and evaluate $L < 1$ or $L > 1$",
        "rationale": "Factorials and exponentials cancel cleanly inside the Ratio Test",
        "cloze": "Which test cleanly handles factorials $n!$ and exponentials $c^n$, and what limit do you compute?",
        "concept": "Ratio Test computing L = lim |a_{n+1}/a_n|",
    },
    "integral": {
        "patch_id": "patch_integral_hypotheses",
        "trigger_when": "When terms like $\\frac{1}{n(\\ln n)^p}$ match an elementary improper integral",
        "avoid_habit": "Jumping straight to integration without proving the three hypotheses",
        "do_instead": "Explicitly prove $f(x)$ is continuous, positive, and decreasing ($f'(x) < 0$) on $[N, \\infty)$ before integrating",
        "student_seg": "Integrated directly without proving $f$ is decreasing",
        "master_seg": "Verify continuity, positivity, and $f'(x) < 0$ on $[N, \\infty)$, then evaluate the improper integral",
        "rationale": "All three hypotheses are required before invoking the Integral Test",
        "cloze": "Which three hypotheses on $f(x)$ must be verified before applying the Integral Test?",
        "concept": "Continuous, positive, and decreasing (Integral Test)",
    },
    "ast": {
        "patch_id": "patch_ast_monotonicity",
        "trigger_when": "When terms alternate sign with $(-1)^n$ or $(-1)^{n-1}$",
        "avoid_habit": "Checking only $\\lim b_n = 0$ and omitting the monotonicity proof",
        "do_instead": "Verify $b_n > 0$, $\\lim b_n = 0$, and prove $b_n$ is eventually decreasing (e.g., via $f'(x) < 0$ for $x > N$)",
        "student_seg": "Verified $\\lim b_n = 0$ but skipped proving $b_n$ is eventually decreasing",
        "master_seg": "Use $f'(x) < 0$ for $x > N$ to prove eventual monotonicity and complete all three AST checks",
        "rationale": "Without eventual monotonicity, an alternating series with $b_n \\to 0$ can still diverge",
        "cloze": "Besides $b_n > 0$ and $\\lim b_n = 0$, what third hypothesis must be proved for AST?",
        "concept": "Eventually decreasing / monotonicity (AST)",
    },
    "divergence": {
        "patch_id": "patch_check_nth_term",
        "trigger_when": "When numerator and denominator share the same degree or $a_n$ fails to approach $0$",
        "avoid_habit": "Trying the Ratio Test (giving inconclusive $L = 1$) instead of checking $\\lim a_n$ first",
        "do_instead": "Compute $\\lim_{n\\to\\infty} a_n$ first; if $\\neq 0$, conclude divergence immediately via the Divergence Test",
        "student_seg": "Tried the Ratio Test and got stuck at $L = 1$",
        "master_seg": "Compute $\\lim a_n \\neq 0$ and conclude divergence in one step via the Divergence Test",
        "rationale": "Non-zero term limit is the fastest rigorous proof of divergence",
        "cloze": "When $\\lim_{n\\to\\infty} a_n \\neq 0$, which test proves divergence immediately?",
        "concept": "Divergence Test (nth-Term Test)",
    },
    "root": {
        "patch_id": "patch_root_nth_power",
        "trigger_when": "When the entire $n$th term is raised to the $n$th power $(\\cdot)^n$",
        "avoid_habit": "Applying the Ratio Test and getting bogged down in messy algebra",
        "do_instead": "Apply the Root Test to strip the $n$th power and check $L = \\lim |a_n|^{1/n} < 1$",
        "student_seg": "Attempted the Ratio Test and got stuck simplifying powers",
        "master_seg": "Switch to the Root Test to evaluate $L = \\lim |a_n|^{1/n} < 1$ directly",
        "rationale": "Taking the $n$th root immediately cancels whole-term $n$th powers",
        "cloze": "Which test simplifies series whose entire term is raised to the $n$th power?",
        "concept": "Root Test computing lim |a_n|^{1/n}",
    },
    "lct": {
        "patch_id": "patch_lct_pivot",
        "trigger_when": "When a subtracted term in the denominator reverses the inequality direction for Direct Comparison",
        "avoid_habit": "Forcing a direct $\\le$ inequality in the wrong direction",
        "do_instead": "Keep your dominant benchmark $b_n$, state $a_n > 0, b_n > 0$, and compute $\\lim (a_n / b_n)$ via LCT",
        "student_seg": "Tried dropping a negative denominator term while claiming a $\\le$ bound",
        "master_seg": "Switch to Limit Comparison (LCT): verify $a_n > 0, b_n > 0$ and compute $\\lim (a_n / b_n) \\in (0, \\infty)$",
        "rationale": "LCT bypasses inequality-direction flips caused by lower-order subtracted terms",
        "cloze": "When subtracting a term in the denominator reverses your DCT inequality, which test and prerequisite replace it?",
        "concept": "Limit Comparison Test (LCT) after verifying a_n > 0 and b_n > 0",
    },
}
