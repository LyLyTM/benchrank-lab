"""Exact arithmetic for how benchmark design and scoring shape rankings.

A leaderboard is a matrix: rows are models, columns are tasks, entries
are rational scores (higher is better).  The published ranking is the
order of the plain mean over tasks.  This module rebuilds that ranking
under alternative *designs* (bootstrap resampling of tasks, subsets of
tasks, task-kind weights, duplicated or rescaled tasks, extra entrants)
and alternative *scoring rules* (median, trimmed mean, midrank mean,
per-task normalisation, pairwise win rate, ...), and measures exactly
how often leading pairs reverse, how often the leader changes, and how
large the set of candidate best models is.

Everything is computed with ``fractions.Fraction``; censuses enumerate
the full finite space (task multisets with multinomial weights, task
subsets, weight-grid points, sign flips) instead of sampling, so every
reported probability is exact for the stated finite model.  The only
floats are square roots of projected variances in the task-allocation
projection.

The formalisation is the lab's own.  It is inspired by Cai et al.,
"Experimental design and scoring shape model rankings across
biological AI benchmarks", arXiv:2612.40659 (abstract only); it does
not reproduce their six benchmarks, their confidence sets, or their
ProteinGym projection.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Dict, Iterable, List, Sequence, Tuple

Matrix = Tuple[Tuple[Fraction, ...], ...]
Pair = Tuple[int, int]


def F(x) -> Fraction:
    """Coerce an int/Fraction/str to Fraction (floats are rejected)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        raise TypeError("float scores are not exact; use Fraction or str")
    return Fraction(x)


def as_matrix(rows: Sequence[Sequence]) -> Matrix:
    """Validate and freeze a score matrix (models x tasks)."""
    mat = tuple(tuple(F(v) for v in row) for row in rows)
    if not mat or not mat[0]:
        raise ValueError("matrix must have at least one model and one task")
    width = len(mat[0])
    if any(len(row) != width for row in mat):
        raise ValueError("all rows must have the same number of tasks")
    return mat


def n_models(mat: Matrix) -> int:
    return len(mat)


def n_tasks(mat: Matrix) -> int:
    return len(mat[0])


def pairs(mat: Matrix) -> List[Pair]:
    return [(i, j) for i in range(len(mat)) for j in range(i + 1, len(mat))]


def weighted_scores(mat: Matrix, weights: Sequence) -> Tuple[Fraction, ...]:
    """Weighted mean score per model; weights need not sum to one."""
    w = [F(x) for x in weights]
    if len(w) != n_tasks(mat):
        raise ValueError("one weight per task required")
    total = sum(w)
    if total == 0:
        raise ValueError("weights must not sum to zero")
    return tuple(
        sum(wi * s for wi, s in zip(w, row)) / total for row in mat
    )


def mean_scores(mat: Matrix) -> Tuple[Fraction, ...]:
    return weighted_scores(mat, [Fraction(1)] * n_tasks(mat))


def leaders(scores: Sequence[Fraction]) -> Tuple[int, ...]:
    best = max(scores)
    return tuple(i for i, s in enumerate(scores) if s == best)


def sign(x: Fraction) -> int:
    return (x > 0) - (x < 0)


def pair_signs(scores: Sequence[Fraction]) -> Dict[Pair, int]:
    return {
        (i, j): sign(scores[i] - scores[j])
        for i in range(len(scores))
        for j in range(i + 1, len(scores))
    }


# ----------------------------------------------------------------------
# Scoring rules: each maps a matrix to one exact score per model.
# ----------------------------------------------------------------------

def _median(values: Sequence[Fraction]) -> Fraction:
    vals = sorted(values)
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2


def _trimmed_mean(values: Sequence[Fraction]) -> Fraction:
    vals = sorted(values)
    if len(vals) >= 3:
        vals = vals[1:-1]
    return sum(vals) / len(vals)


def _midranks(column: Sequence[Fraction]) -> List[Fraction]:
    """Rank points per model in one task; best gets the largest value.

    Ties share the average of the positions they occupy (midrank), so
    the points always sum to M(M+1)/2 for M models.
    """
    order = sorted(range(len(column)), key=lambda i: column[i])
    points = [Fraction(0)] * len(column)
    pos = 0
    while pos < len(order):
        end = pos
        while end + 1 < len(order) and column[order[end + 1]] == column[order[pos]]:
            end += 1
        avg = Fraction(pos + 1 + end + 1, 2)
        for k in range(pos, end + 1):
            points[order[k]] = avg
        pos = end + 1
    return points


def transform_scores(mat: Matrix, method: str) -> Tuple[Fraction, ...]:
    """Aggregate a matrix under one scoring rule (exact)."""
    m, t = n_models(mat), n_tasks(mat)
    if method == "mean":
        return mean_scores(mat)
    if method == "median":
        return tuple(_median(row) for row in mat)
    if method == "trimmed_mean":
        return tuple(_trimmed_mean(row) for row in mat)
    if method == "min":
        return tuple(min(row) for row in mat)
    if method == "max":
        return tuple(max(row) for row in mat)
    if method == "midrank_mean":
        totals = [Fraction(0)] * m
        for c in range(t):
            pts = _midranks([mat[i][c] for i in range(m)])
            for i in range(m):
                totals[i] += pts[i]
        return tuple(x / t for x in totals)
    if method == "maxnorm_mean":
        # Divide each task by its best score before averaging.
        totals = [Fraction(0)] * m
        for c in range(t):
            best = max(mat[i][c] for i in range(m))
            if best == 0:
                raise ValueError("maxnorm undefined when a task max is 0")
            for i in range(m):
                totals[i] += mat[i][c] / best
        return tuple(x / t for x in totals)
    if method == "minmax_mean":
        # Rescale each task to [0, 1] by its observed range.  This rule
        # depends on the entrant pool: adding a model rescales everyone.
        totals = [Fraction(0)] * m
        for c in range(t):
            lo = min(mat[i][c] for i in range(m))
            hi = max(mat[i][c] for i in range(m))
            for i in range(m):
                totals[i] += Fraction(1, 2) if hi == lo else (mat[i][c] - lo) / (hi - lo)
        return tuple(x / t for x in totals)
    if method == "win_rate":
        # Fraction of (opponent, task) cells won, ties counting half.
        totals = [Fraction(0)] * m
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                for c in range(t):
                    d = sign(mat[i][c] - mat[j][c])
                    totals[i] += Fraction(1) if d > 0 else Fraction(1, 2) if d == 0 else Fraction(0)
        denom = (m - 1) * t
        return tuple(x / denom for x in totals)
    raise ValueError(f"unknown scoring method: {method!r}")


SCORING_METHODS = (
    "mean",
    "median",
    "trimmed_mean",
    "min",
    "max",
    "midrank_mean",
    "maxnorm_mean",
    "minmax_mean",
    "win_rate",
)


# ----------------------------------------------------------------------
# Census machinery: a rebuild census is a list of (weight, scores).
# ----------------------------------------------------------------------

def _summarise(
    mat: Matrix,
    rebuilds: Iterable[Tuple[Fraction, Tuple[Fraction, ...]]],
) -> dict:
    """Exact leader/pair statistics of rebuilds vs the published mean."""
    base = mean_scores(mat)
    base_leaders = leaders(base)
    base_signs = pair_signs(base)
    m = n_models(mat)
    leader_credit = [Fraction(0)] * m       # ties split evenly
    leader_inclusion = [Fraction(0)] * m    # P(model is among leaders)
    pair_reversal = {p: Fraction(0) for p in base_signs}
    pair_tie = {p: Fraction(0) for p in base_signs}
    expected_changed = Fraction(0)          # reversed pairs + half ties
    expected_leader_set = Fraction(0)
    leader_from_base = Fraction(0)          # P(some leader was a base leader)
    total = Fraction(0)
    for weight, scores in rebuilds:
        if weight == 0:
            continue
        total += weight
        lead = leaders(scores)
        expected_leader_set += weight * len(lead)
        if any(i in base_leaders for i in lead):
            leader_from_base += weight
        for i in lead:
            leader_credit[i] += weight / len(lead)
            leader_inclusion[i] += weight
        signs = pair_signs(scores)
        changed = Fraction(0)
        for p, s0 in base_signs.items():
            s = signs[p]
            if s0 != 0 and s == -s0:
                pair_reversal[p] += weight
                changed += 1
            elif s == 0 and s0 != 0:
                pair_tie[p] += weight
                changed += Fraction(1, 2)
            elif s0 == 0 and s != 0:
                # A published tie broken either way counts as half a change.
                pair_tie[p] += weight
                changed += Fraction(1, 2)
        expected_changed += weight * changed
    if total == 0:
        raise ValueError("empty census")
    n_pairs = len(base_signs)
    return {
        "base_scores": base,
        "base_leaders": base_leaders,
        "leader_credit": tuple(x / total for x in leader_credit),
        "leader_inclusion": tuple(x / total for x in leader_inclusion),
        "pair_reversal": {p: v / total for p, v in pair_reversal.items()},
        "pair_tie": {p: v / total for p, v in pair_tie.items()},
        "mean_pair_reversal": sum(pair_reversal.values()) / total / n_pairs,
        "expected_changed_pairs": expected_changed / total,
        "expected_leader_set_size": expected_leader_set / total,
        "leader_from_base": leader_from_base / total,
        "total_weight": total,
    }


def _compositions(total: int, parts: int) -> Iterable[Tuple[int, ...]]:
    """All ways to write ``total`` as an ordered sum of ``parts`` >= 0."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _multinomial(counts: Sequence[int]) -> int:
    result = math.factorial(sum(counts))
    for c in counts:
        result //= math.factorial(c)
    return result


def bootstrap_census(mat: Matrix) -> dict:
    """Resample tasks with replacement (same count), census over multisets.

    Each multiset of tasks is weighted by its multinomial probability,
    so this equals enumerating all T**T ordered resamples exactly.
    """
    t = n_tasks(mat)
    denom = t ** t

    def rebuilds():
        for counts in _compositions(t, t):
            weight = Fraction(_multinomial(counts), denom)
            yield weight, weighted_scores(mat, counts)

    return _summarise(mat, rebuilds())


def bootstrap_pair_reversal_dp(mat: Matrix) -> Dict[Pair, Fraction]:
    """Exact bootstrap pair-reversal probabilities via convolution DP.

    The full multiset census enumerates C(2T-1, T-1) task multisets,
    which explodes for large T.  A single pair only needs the
    distribution of the sum of its per-task differences under
    resampling, which is a T-fold convolution: exact, and fast for
    T in the dozens.  Leader statistics still need the full census.
    """
    t = n_tasks(mat)
    base = mean_scores(mat)
    out: Dict[Pair, Fraction] = {}
    for i, j in pairs(mat):
        diffs = pair_diffs(mat, i, j)
        # Scale to integers so sums are exact dict keys.
        scale = 1
        for d in diffs:
            scale = scale * d.denominator // math.gcd(scale, d.denominator)
        steps = [int(d * scale) for d in diffs]
        dist: Dict[int, int] = {0: 1}
        for _ in range(t):
            nxt: Dict[int, int] = {}
            for total, count in dist.items():
                for s in steps:
                    nxt[total + s] = nxt.get(total + s, 0) + count
            dist = nxt
        base_sign = sign(base[i] - base[j])
        if base_sign == 0:
            out[(i, j)] = Fraction(0)
        else:
            reversed_count = sum(
                count for total, count in dist.items() if sign(total) == -base_sign
            )
            out[(i, j)] = Fraction(reversed_count, t ** t)
    return out


def subset_census(mat: Matrix, size: int) -> dict:
    """All task subsets of ``size``, uniformly weighted (design census)."""
    t = n_tasks(mat)
    if not 1 <= size <= t:
        raise ValueError("subset size out of range")
    subsets = list(itertools.combinations(range(t), size))
    weight = Fraction(1, len(subsets))

    def rebuilds():
        for subset in subsets:
            w = [Fraction(1) if c in subset else Fraction(0) for c in range(t)]
            yield weight, weighted_scores(mat, w)

    return _summarise(mat, rebuilds())


def weight_grid_census(mat: Matrix, denominator: int) -> dict:
    """All task-weight vectors on the simplex grid k/denominator.

    Grid points are weighted uniformly.  That is a census of scoring
    choices, not a uniform draw from the simplex volume; the lab says
    so wherever the number is used.
    """
    t = n_tasks(mat)
    points = list(_compositions(denominator, t))
    weight = Fraction(1, len(points))

    def rebuilds():
        for counts in points:
            yield weight, weighted_scores(mat, counts)

    result = _summarise(mat, rebuilds())
    result["grid_points"] = len(points)
    # Reversal rate split by how concentrated the weights are.
    base_signs = pair_signs(mean_scores(mat))
    by_concentration: Dict[Fraction, List[Fraction]] = {}
    for counts in points:
        conc = Fraction(max(counts), denominator)
        signs = pair_signs(weighted_scores(mat, counts))
        changed = sum(
            Fraction(1) if base_signs[p] != 0 and signs[p] == -base_signs[p]
            else Fraction(1, 2) if signs[p] != base_signs[p]
            else Fraction(0)
            for p in base_signs
        )
        bucket = by_concentration.setdefault(conc, [Fraction(0), Fraction(0)])
        bucket[0] += changed / len(base_signs)
        bucket[1] += 1
    result["changed_by_concentration"] = {
        conc: total / count for conc, (total, count) in sorted(by_concentration.items())
    }
    return result


def scoring_census(mat: Matrix, methods: Sequence[str] = SCORING_METHODS) -> dict:
    """Rebuild under each scoring rule on the full task set."""
    weight = Fraction(1, len(methods))
    result = _summarise(
        mat, ((weight, transform_scores(mat, method)) for method in methods)
    )
    result["per_method"] = {
        method: {
            "scores": transform_scores(mat, method),
            "leaders": leaders(transform_scores(mat, method)),
        }
        for method in methods
    }
    return result


def combined_census(mat: Matrix, methods: Sequence[str] = SCORING_METHODS) -> dict:
    """Bootstrap design x scoring rule, with a design/scoring split.

    Returns the pair-change rate for design-only rebuilds (bootstrap,
    mean scoring), scoring-only rebuilds (full tasks, each rule) and
    both together, plus the interaction term
    both - design - scoring + baseline(=0 changed pairs by definition
    only when the mean rule on full tasks is the reference; here the
    reference rebuild itself is included in each census, so the
    interaction is reported as both - design - scoring and read as
    "extra change beyond adding the two sources").
    """
    t = n_tasks(mat)
    denom = t ** t
    multisets = [
        (Fraction(_multinomial(counts), denom), counts)
        for counts in _compositions(t, t)
    ]

    def resampled(counts: Sequence[int]) -> Matrix:
        cols: List[int] = []
        for c, k in enumerate(counts):
            cols.extend([c] * k)
        return tuple(tuple(row[c] for c in cols) for row in mat)

    def both():
        for weight, counts in multisets:
            sub = resampled(counts)
            for method in methods:
                yield weight / len(methods), transform_scores(sub, method)

    design = bootstrap_census(mat)
    scoring = scoring_census(mat, methods)
    together = _summarise(mat, both())
    n_pairs = len(pairs(mat))
    design_rate = design["expected_changed_pairs"] / n_pairs
    scoring_rate = scoring["expected_changed_pairs"] / n_pairs
    both_rate = together["expected_changed_pairs"] / n_pairs
    return {
        "design": design,
        "scoring": scoring,
        "both": together,
        "design_changed_rate": design_rate,
        "scoring_changed_rate": scoring_rate,
        "both_changed_rate": both_rate,
        "interaction": both_rate - design_rate - scoring_rate,
    }


# ----------------------------------------------------------------------
# Resolved pairs and the candidate-best set (sign-flip census).
# ----------------------------------------------------------------------

def sign_flip_pvalue(diffs: Sequence[Fraction]) -> Fraction:
    """Exact two-sided sign-flip p-value for paired per-task differences.

    Enumerates all 2**T sign assignments; p is the fraction whose
    |mean| is at least the observed |mean|.  This is the lab's
    resolution test, not the paper's confidence procedure.
    """
    d = [F(x) for x in diffs]
    if not d:
        raise ValueError("need at least one task")
    observed = abs(sum(d))
    extreme = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        if abs(sum(s * x for s, x in zip(signs, d))) >= observed:
            extreme += 1
    return Fraction(extreme, 2 ** len(d))


def pair_diffs(mat: Matrix, i: int, j: int) -> Tuple[Fraction, ...]:
    return tuple(mat[i][c] - mat[j][c] for c in range(n_tasks(mat)))


def resolved_pairs(mat: Matrix, alpha: Fraction) -> Dict[Pair, bool]:
    """A pair is resolved when its sign-flip p-value is at most alpha
    and the published mean difference is non-zero."""
    base = mean_scores(mat)
    out = {}
    for i, j in pairs(mat):
        out[(i, j)] = (
            base[i] != base[j]
            and sign_flip_pvalue(pair_diffs(mat, i, j)) <= alpha
        )
    return out


def candidate_set(mat: Matrix, alpha: Fraction) -> Tuple[int, ...]:
    """Models not resolved-worse than a published leader.

    A model leaves the candidate set only if some leader beats it by a
    resolved pair difference.  With few tasks the sign-flip test has a
    p-value floor of 2/2**T, so small benchmarks may be unable to
    resolve anything at strict alpha -- that floor is part of the lab.
    """
    base = mean_scores(mat)
    lead = leaders(base)
    keep = []
    for i in range(n_models(mat)):
        excluded = False
        for j in lead:
            if i == j:
                continue
            if base[j] > base[i] and sign_flip_pvalue(pair_diffs(mat, j, i)) <= alpha:
                excluded = True
                break
        if not excluded:
            keep.append(i)
    return tuple(keep)


def reversal_by_resolution(mat: Matrix, alpha: Fraction) -> dict:
    """Bootstrap reversal rate split by resolved vs unresolved pairs."""
    boot = bootstrap_census(mat)
    resolved = resolved_pairs(mat, alpha)
    groups: Dict[bool, List[Fraction]] = {True: [], False: []}
    for p, is_resolved in resolved.items():
        groups[is_resolved].append(boot["pair_reversal"][p])
    return {
        "resolved": resolved,
        "n_resolved": len(groups[True]),
        "n_unresolved": len(groups[False]),
        "resolved_reversal": (
            sum(groups[True]) / len(groups[True]) if groups[True] else None
        ),
        "unresolved_reversal": (
            sum(groups[False]) / len(groups[False]) if groups[False] else None
        ),
        "bootstrap": boot,
    }


# ----------------------------------------------------------------------
# Task kinds: new experiments of known kinds vs new kinds.
# ----------------------------------------------------------------------

def kind_mean_matrix(mat: Matrix, kinds: Sequence) -> Tuple[Matrix, Tuple]:
    """Collapse tasks to one mean column per kind (order of first sight)."""
    if len(kinds) != n_tasks(mat):
        raise ValueError("one kind per task required")
    order: List = []
    for k in kinds:
        if k not in order:
            order.append(k)
    cols = []
    for k in order:
        idx = [c for c in range(n_tasks(mat)) if kinds[c] == k]
        cols.append(
            tuple(sum(mat[i][c] for c in idx) / len(idx) for i in range(n_models(mat)))
        )
    collapsed = tuple(
        tuple(cols[k][i] for k in range(len(order))) for i in range(n_models(mat))
    )
    return collapsed, tuple(order)


def within_kind_census(mat: Matrix, kinds: Sequence) -> dict:
    """Bootstrap tasks inside each kind, keeping kind counts fixed.

    This is "new experiments of the kinds already included".
    """
    groups: Dict[object, List[int]] = {}
    for c, k in enumerate(kinds):
        groups.setdefault(k, []).append(c)
    group_list = list(groups.values())
    # Ordered resamples per group; product over groups, uniform weight.
    options = [
        list(itertools.product(idx, repeat=len(idx))) for idx in group_list
    ]
    total = 1
    for opt in options:
        total *= len(opt)
    weight = Fraction(1, total)

    def rebuilds():
        for combo in itertools.product(*options):
            counts = [0] * n_tasks(mat)
            for draw in combo:
                for c in draw:
                    counts[c] += 1
            yield weight, weighted_scores(mat, counts)

    return _summarise(mat, rebuilds())


def kind_weight_census(mat: Matrix, kinds: Sequence, denominator: int) -> dict:
    """Reweight whole kinds on a simplex grid ("new mix of kinds").

    Each kind's total weight is split evenly over its tasks.  Compared
    with the within-kind census this isolates how much of the ranking
    instability is about *which kinds* the benchmark covers.
    """
    collapsed, order = kind_mean_matrix(mat, kinds)
    points = list(_compositions(denominator, len(order)))
    weight = Fraction(1, len(points))
    return _summarise(
        mat,
        ((weight, weighted_scores(collapsed, counts)) for counts in points),
    )


def leave_one_kind_out(mat: Matrix, kinds: Sequence) -> dict:
    """Drop each kind in turn (uniform over kinds)."""
    order: List = []
    for k in kinds:
        if k not in order:
            order.append(k)
    if len(order) < 2:
        raise ValueError("need at least two kinds")
    weight = Fraction(1, len(order))

    def rebuilds():
        for dropped in order:
            w = [
                Fraction(0) if kinds[c] == dropped else Fraction(1)
                for c in range(n_tasks(mat))
            ]
            yield weight, weighted_scores(mat, w)

    return _summarise(mat, rebuilds())


# ----------------------------------------------------------------------
# Design edits: duplicate, rescale, add entrants, add tasks.
# ----------------------------------------------------------------------

def duplicate_task(mat: Matrix, task: int, copies: int) -> Matrix:
    """Append ``copies`` extra copies of one task (correlated design)."""
    if copies < 0:
        raise ValueError("copies must be non-negative")
    return tuple(row + (row[task],) * copies for row in mat)


def scale_task(mat: Matrix, task: int, factor) -> Matrix:
    """Multiply one task's scores by a positive factor (scale dominance)."""
    f = F(factor)
    if f <= 0:
        raise ValueError("factor must be positive")
    return tuple(
        tuple(v * f if c == task else v for c, v in enumerate(row)) for row in mat
    )


def add_entrants(mat: Matrix, rows: Sequence[Sequence]) -> Matrix:
    extra = as_matrix(rows)
    if n_tasks(extra) != n_tasks(mat):
        raise ValueError("entrants must have scores on the same tasks")
    return mat + extra


def entrant_pair_changes(
    mat: Matrix, rows: Sequence[Sequence], method: str = "minmax_mean"
) -> dict:
    """Pair-order changes among original models after adding entrants.

    Mean/median/midrank-style rules can also move (midrank and win rate
    depend on the pool); the plain mean cannot.  The census here is a
    single deterministic before/after comparison.
    """
    before = transform_scores(mat, method)
    bigger = add_entrants(mat, rows)
    after = transform_scores(bigger, method)[: n_models(mat)]
    changes = []
    for i, j in pairs(mat):
        s0, s1 = sign(before[i] - before[j]), sign(after[i] - after[j])
        if s0 != s1:
            changes.append(((i, j), s0, s1))
    return {
        "method": method,
        "before": before,
        "after_originals": after,
        "changed_pairs": changes,
        "leaders_before": leaders(before),
        "leaders_after": leaders(transform_scores(bigger, method)),
    }


def allocation_projection(
    type_counts: Sequence[int],
    type_variances: Sequence,
    added: int,
    strategy: str,
) -> dict:
    """Projected resolution when adding tasks of known types.

    Estimand: the mean pair difference averaged equally over types.
    With n_t tasks of type t and per-task difference variance
    sigma_t^2, Var(estimate) = sum_t sigma_t^2 / (K^2 n_t), exact in
    Fraction.  Strategies for placing ``added`` new tasks:
    ``proportional`` (keep current shares, largest remainder),
    ``least_represented`` (greedy: always add to the smallest type),
    ``variance_greedy`` (greedy: largest exact variance reduction).
    Resolution is reported as sqrt(Var) (float) and as an exact
    variance ratio against the current design.
    """
    counts = list(type_counts)
    variances = [F(v) for v in type_variances]
    if len(counts) != len(variances) or not counts:
        raise ValueError("counts and variances must align and be non-empty")
    if any(c <= 0 for c in counts) or added < 0:
        raise ValueError("counts must be positive and added non-negative")
    k = len(counts)

    def variance(cs: Sequence[int]) -> Fraction:
        return sum(v / c for v, c in zip(variances, cs)) / (k * k)

    before = variance(counts)
    new = list(counts)
    if strategy == "proportional":
        total = sum(counts)
        quotas = [Fraction(added * c, total) for c in counts]
        floors = [q.numerator // q.denominator for q in quotas]
        remainder = added - sum(floors)
        order = sorted(range(k), key=lambda i: quotas[i] - floors[i], reverse=True)
        for i in order[:remainder]:
            floors[i] += 1
        new = [c + f for c, f in zip(counts, floors)]
    elif strategy == "least_represented":
        for _ in range(added):
            i = min(range(k), key=lambda j: (new[j], j))
            new[i] += 1
    elif strategy == "variance_greedy":
        for _ in range(added):
            best_i, best_var = None, None
            for i in range(k):
                trial = list(new)
                trial[i] += 1
                v = variance(trial)
                if best_var is None or v < best_var:
                    best_i, best_var = i, v
            new[best_i] += 1
    else:
        raise ValueError(f"unknown strategy: {strategy!r}")
    after = variance(new)
    return {
        "strategy": strategy,
        "counts_before": tuple(counts),
        "counts_after": tuple(new),
        "variance_before": before,
        "variance_after": after,
        "variance_ratio": after / before if before else None,
        "resolution_ratio": math.sqrt(float(after / before)) if before else None,
    }


def effective_task_weight(mat: Matrix, task: int) -> Fraction:
    """Share of the plain mean carried by one task column identity.

    Counts exact duplicate columns: a task duplicated d times carries
    weight d/T in the mean, which is how correlated designs quietly
    reweight kinds.
    """
    column = tuple(mat[i][task] for i in range(n_models(mat)))
    dupes = sum(
        1
        for c in range(n_tasks(mat))
        if tuple(mat[i][c] for i in range(n_models(mat))) == column
    )
    return Fraction(dupes, n_tasks(mat))
