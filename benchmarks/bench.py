"""Ten exact tables on how design and scoring shape a leaderboard.

Run: python3 -m benchmarks.bench
All probabilities are exact Fractions from full censuses (task
multisets, subsets, weight grids, sign flips) or convolution DP;
floats appear only when printing and for sqrt resolution ratios.
"""

from fractions import Fraction

from benchrank.core import (
    SCORING_METHODS,
    allocation_projection,
    as_matrix,
    bootstrap_census,
    bootstrap_pair_reversal_dp,
    candidate_set,
    combined_census,
    duplicate_task,
    effective_task_weight,
    entrant_pair_changes,
    kind_weight_census,
    leaders,
    leave_one_kind_out,
    mean_scores,
    pair_diffs,
    pairs,
    resolved_pairs,
    reversal_by_resolution,
    scale_task,
    sign_flip_pvalue,
    subset_census,
    transform_scores,
    weight_grid_census,
    within_kind_census,
)

NAMES = ("A", "B", "C", "D", "E")
KINDS = ("X", "X", "Y", "Y", "Z", "Z")
# Specialist matrix: A/C/D each own one task kind, B is balanced,
# E spikes on alternate tasks.  Published means: C 75.67, B = D 75.5,
# A 74.33, E 72.5 -- the leader's margin is 1/6 of a point.
SPECIALIST = as_matrix(
    [
        [92, 90, 68, 70, 62, 64],
        [78, 77, 76, 75, 74, 73],
        [64, 66, 94, 92, 68, 70],
        [66, 68, 68, 70, 92, 89],
        [60, 85, 60, 85, 60, 85],
    ]
)
# Consistent matrix: A > B > C > D on almost every task; E spikes.
CONSISTENT = as_matrix(
    [
        [84, 82, 85, 83, 86, 84, 82, 85],
        [81, 80, 82, 84, 83, 82, 79, 83],
        [77, 76, 78, 77, 79, 78, 76, 78],
        [68, 69, 67, 68, 70, 69, 68, 67],
        [88, 74, 88, 74, 88, 74, 88, 74],
    ]
)


def pct(x) -> str:
    return f"{100 * float(x):6.2f}%"


def leader_str(scores) -> str:
    return "/".join(NAMES[i] for i in leaders(scores))


def table1() -> None:
    print("== 1. Specialist matrix: published mean vs bootstrap census ==")
    base = mean_scores(SPECIALIST)
    boot = bootstrap_census(SPECIALIST)
    print("model  mean   boot leader credit  boot leader inclusion")
    for i, name in enumerate(NAMES):
        print(
            f"  {name}   {float(base[i]):6.2f}   "
            f"{pct(boot['leader_credit'][i])}            "
            f"{pct(boot['leader_inclusion'][i])}"
        )
    print(f"mean pair-reversal rate      {pct(boot['mean_pair_reversal'])}")
    print(f"expected changed pairs /10   {float(boot['expected_changed_pairs']):.3f}")
    print(f"P(leader is published leader){pct(boot['leader_from_base'])}")


def table2() -> None:
    print("\n== 2. Pairs: gap, sign-flip p, bootstrap reversal (specialist) ==")
    boot = bootstrap_census(SPECIALIST)
    base = mean_scores(SPECIALIST)
    for i, j in pairs(SPECIALIST):
        p = sign_flip_pvalue(pair_diffs(SPECIALIST, i, j))
        print(
            f"  {NAMES[i]}-{NAMES[j]}  gap {float(base[i] - base[j]):+6.2f}  "
            f"p {float(p):.4f}  reversal {pct(boot['pair_reversal'][(i, j)])}"
        )
    for alpha in (Fraction(1, 20), Fraction(1, 5)):
        cand = candidate_set(SPECIALIST, alpha)
        print(
            f"alpha={alpha}: resolved "
            f"{sum(resolved_pairs(SPECIALIST, alpha).values())}/10, "
            f"candidate set {''.join(NAMES[i] for i in cand)}"
        )


def table3() -> None:
    print("\n== 3. Scoring rules on the full task set (specialist) ==")
    from benchrank.core import pair_signs

    base_signs = pair_signs(mean_scores(SPECIALIST))
    for method in SCORING_METHODS:
        scores = transform_scores(SPECIALIST, method)
        signs = pair_signs(scores)
        changed = sum(
            Fraction(1)
            if base_signs[p] != 0 and signs[p] == -base_signs[p]
            else Fraction(1, 2)
            if signs[p] != base_signs[p]
            else Fraction(0)
            for p in base_signs
        )
        print(
            f"  {method:14s} leader {leader_str(scores):3s} "
            f"changed pairs {float(changed):4.1f}/10  "
            f"scores {[round(float(s), 3) for s in scores]}"
        )


def table4() -> None:
    print("\n== 4. Design vs scoring vs both (changed-pair rate) ==")
    combined = combined_census(SPECIALIST)
    print(f"  design only (bootstrap tasks, mean)   {pct(combined['design_changed_rate'])}")
    print(f"  scoring only (full tasks, 9 rules)    {pct(combined['scoring_changed_rate'])}")
    print(f"  both together                         {pct(combined['both_changed_rate'])}")
    print(f"  interaction (both-design-scoring)     {pct(combined['interaction'])}")


def table5() -> None:
    print("\n== 5. Resolved vs unresolved pairs (consistent matrix) ==")
    result = reversal_by_resolution(CONSISTENT, Fraction(1, 20))
    boot = result["bootstrap"]
    print(f"  resolved pairs    {result['n_resolved']}/10  "
          f"mean reversal {pct(result['resolved_reversal'])}")
    print(f"  unresolved pairs  {result['n_unresolved']}/10  "
          f"mean reversal {pct(result['unresolved_reversal'])}")
    cand = candidate_set(CONSISTENT, Fraction(1, 20))
    print(f"  candidate set     {''.join(NAMES[i] for i in cand)}")
    print("  bootstrap leader credit "
          + " ".join(f"{NAMES[i]} {pct(boot['leader_credit'][i])}" for i in range(5)))


def table6() -> None:
    print("\n== 6. New experiments of known kinds vs new kind mix ==")
    within = within_kind_census(SPECIALIST, KINDS)
    kindw = kind_weight_census(SPECIALIST, KINDS, 6)
    loko = leave_one_kind_out(SPECIALIST, KINDS)
    for label, result in (
        ("within-kind bootstrap", within),
        ("kind-weight grid d=6 ", kindw),
        ("leave-one-kind-out   ", loko),
    ):
        print(
            f"  {label} changed {float(result['expected_changed_pairs']):.3f}/10  "
            "leader " + " ".join(
                f"{NAMES[i]} {pct(result['leader_credit'][i])}" for i in range(5)
            )
        )


def table7() -> None:
    print("\n== 7. Task subsets and weight grids (specialist) ==")
    for size in range(1, 7):
        result = subset_census(SPECIALIST, size)
        print(
            f"  subsets size {size}: changed "
            f"{float(result['expected_changed_pairs']):.3f}/10  leader "
            + " ".join(f"{NAMES[i]} {pct(result['leader_credit'][i])}" for i in range(5))
        )
    for denom in (2, 3, 4, 6, 8, 12):
        result = weight_grid_census(SPECIALIST, denom)
        print(
            f"  weight grid d={denom:2d} ({result['grid_points']:5d} pts): "
            f"changed rate {pct(result['expected_changed_pairs'] / 10)}  "
            f"B leader {pct(result['leader_credit'][1])}"
        )
    grid = weight_grid_census(SPECIALIST, 6)
    print("  changed rate by max task weight (d=6): "
          + ", ".join(
              f"{conc}: {pct(rate)}"
              for conc, rate in grid["changed_by_concentration"].items()
          ))


def table8() -> None:
    print("\n== 8. Adding 50 tasks: where they go decides the resolution ==")
    scenarios = (
        ((20, 4, 2), (100, 100, 100)),
        ((20, 4, 2), (100, 400, 25)),
        ((30, 10, 5, 5), (50, 50, 50, 50)),
    )
    for counts, variances in scenarios:
        print(f"  counts {counts} variances {variances}")
        for strategy in ("proportional", "least_represented", "variance_greedy"):
            proj = allocation_projection(counts, variances, 50, strategy)
            print(
                f"    {strategy:18s} -> {proj['counts_after']}  "
                f"resolution x{proj['resolution_ratio']:.4f} "
                f"(narrows {100 * (1 - proj['resolution_ratio']):.1f}%)"
            )


def table9() -> None:
    print("\n== 9. Entrant pool, task scale, duplicated task ==")
    for entrant in (0, 50, 100):
        for method in ("mean", "minmax_mean", "maxnorm_mean", "midrank_mean"):
            result = entrant_pair_changes(SPECIALIST, [[entrant] * 6], method)
            print(
                f"  add entrant {entrant:3d} {method:13s} changed original pairs "
                f"{len(result['changed_pairs'])}/10  leader "
                f"{'/'.join(NAMES[i] for i in result['leaders_before'])} -> "
                f"{'/'.join(NAMES[i] if i < 5 else 'new' for i in result['leaders_after'])}"
            )
    for factor in (2, 5, 10):
        scaled = scale_task(SPECIALIST, 0, factor)
        print(
            f"  scale task1 x{factor}: mean leader {leader_str(mean_scores(scaled))}, "
            f"midrank leader {leader_str(transform_scores(scaled, 'midrank_mean'))}"
        )
    for task, copies in ((0, 1), (0, 3), (4, 2)):
        dup = duplicate_task(SPECIALIST, task, copies)
        print(
            f"  duplicate task{task + 1} +{copies}: mean leader "
            f"{leader_str(mean_scores(dup))}, task weight "
            f"{float(effective_task_weight(dup, task)):.3f}"
        )


def table10() -> None:
    print("\n== 10. More tasks of the same kinds: pair reversal by T (DP) ==")
    for repeat in (1, 2, 3, 4, 6, 8):
        bigger = as_matrix([list(row) * repeat for row in SPECIALIST])
        dp = bootstrap_pair_reversal_dp(bigger)
        mean_rate = sum(dp.values()) / len(dp)
        print(f"  T={6 * repeat:2d}  mean pair-reversal {pct(mean_rate)}")


def main() -> None:
    for table in (
        table1, table2, table3, table4, table5,
        table6, table7, table8, table9, table10,
    ):
        table()


if __name__ == "__main__":
    main()
