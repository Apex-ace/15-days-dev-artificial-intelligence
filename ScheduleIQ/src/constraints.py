"""Count collisions per resource-period and score distribution within each day."""

from collections import Counter, defaultdict
from .chromosome import occupied


def resources(e, g):
    for t in occupied(e, g):
        yield ("Faculty", e.faculty, t)
        yield ("Division", e.division, t)
        yield ("Room", g.room, t)


def assess(c, plan, repeat_weight=4):
    if repeat_weight < 0:
        raise ValueError("repeat_weight cannot be negative.")
    problems = [("Session count", k) for k in sorted(c.events.keys() ^ plan.keys())]
    used = {}
    loads = Counter()
    days = defaultdict(list)
    repeat = Counter()
    for k, g in plan.items():
        if k not in c.events:
            continue
        e = c.events[k]
        problems.extend((error, k) for error in c.errors(e, g))
        for key in resources(e, g):
            if key in used:
                problems.append((key[0], k + " / " + used[key]))
            used[key] = k
        loads[e.faculty] += e.duration
        if g.slot in c.slots:
            day = c.slots[g.slot].weekday
            days[e.division, day].extend(t for t in occupied(e, g) if t in c.slots)
            repeat[e.division, e.subject, day] += 1
    for f, hours in loads.items():
        if hours > c.faculty[f].maximum_weekly_hours:
            problems.append(("Workload", f))
    penalty = sum(repeat_weight * (n - 1) for n in repeat.values())
    for slots in days.values():
        penalty += len(slots) ** 2 + max(slots) - min(slots) + 1 - len(set(slots))
    return problems, penalty
