"""Fixed, annotation-independent temporal sampling of physical images."""
import random
from collections import defaultdict


def stratified_names(groups, count, rng):
    """Round-robin months, randomized within each month, without replacement."""
    if sum(map(len, groups.values())) < count:
        raise ValueError('Not enough images in the chosen month partition')
    buckets = {month: sorted(names) for month, names in sorted(groups.items())}
    for names in buckets.values():
        rng.shuffle(names)
    order = sorted(buckets)
    rng.shuffle(order)
    selected = []
    while len(selected) < count:
        for month in order:
            if buckets[month]:
                selected.append(buckets[month].pop())
                if len(selected) == count:
                    break
    return sorted(selected)


def fixed_subsets(names, development_count=50, evaluation_count=200, seed=2026):
    """Disjoint observation-month pools, then temporal coverage within each pool.

    Evaluation months are picked without annotations. A subset-sum feasibility
    check keeps enough images for both exact counts, even for uneven months.
    'Representative' here means temporal coverage, not guaranteed morphology or
    category balance. No evaluation labels influence image selection.
    """
    if any(not isinstance(n, int) or n <= 0 for n in (development_count, evaluation_count)):
        raise ValueError('Image counts must be positive integers')
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate physical filenames')
    groups = defaultdict(list)
    for name in sorted(names):
        if len(name) < 8 or not name[:8].isdigit():
            raise ValueError('Expected observation date YYYYMMDD in filename')
        groups[name[:6]].append(name)
    rng = random.Random(seed)
    months = sorted(groups)
    rng.shuffle(months)
    # Choose the smallest feasible evaluation pool; order breaks ties by seed.
    possible = {0: ()}
    for month in months:
        for total, chosen in list(possible.items()):
            new_total = total + len(groups[month])
            possible.setdefault(new_total, chosen + (month,))
    feasible = [n for n in possible if evaluation_count <= n <= len(names) - development_count]
    if not feasible:
        raise ValueError('Cannot create exact counts with disjoint observation months')
    evaluation_months = set(possible[min(feasible)])
    evaluation = stratified_names({m: groups[m] for m in sorted(evaluation_months)}, evaluation_count, rng)
    development = stratified_names({m: ns for m, ns in groups.items() if m not in evaluation_months}, development_count, rng)
    return development, evaluation
