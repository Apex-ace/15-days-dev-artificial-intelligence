"""Independent hard-constraint validator and common objective."""
from collections import Counter, defaultdict
from math import ceil
from .chromosome import occupied, Gene
from .config import Config

def resources(e,g):
    for t in occupied(e,g):
        yield ("Faculty",e.faculty,t)
        yield ("Division",e.division,t)
        yield ("Room",g.room,t)

def day_components(c, division, entries):
    slots = set()
    subjects = Counter()
    load = 0
    for e,g in entries:
        slots.update(occupied(e,g))
        subjects[e.subject] += 1
        load += e.duration
    return (sum(max(0,n-1) for n in subjects.values()),
            max(0,load-ceil(c.division_hours[division]/len(c.days))),
            max(slots)-min(slots)+1-len(slots) if slots else 0)

def components(c,plan):
    days = defaultdict(list)
    for k,g in plan.items():
        if k in c.events and isinstance(g,Gene) and g.slot in c.day_of:
            e = c.events[k]
            days[e.division,c.day_of[g.slot]].append((e,g))
    values = [day_components(c,d,entries) for (d,_),entries in days.items()]
    return dict(zip(("repeated_sessions","overload_periods","idle_periods"),map(sum,zip(*values)))) if values else dict(repeated_sessions=0,overload_periods=0,idle_periods=0)

def score(parts,config=Config()):
    return (config.repeat_weight*parts["repeated_sessions"] +
            config.balance_weight*parts["overload_periods"] +
            config.gap_weight*parts["idle_periods"])

def assess(c,plan,config=Config()):
    problems = [("Session count",k) for k in sorted(c.events.keys() ^ plan.keys())]
    used, loads = {}, Counter()
    for k,g in plan.items():
        if k not in c.events: continue
        e = c.events[k]
        problems.extend((err,k) for err in c.errors(e,g))
        if not isinstance(g,Gene) or not isinstance(g.slot,int): continue
        for resource in resources(e,g):
            if resource in used:
                problems.append((resource[0],f"{used[resource]} / {k}"))
            used[resource] = k
        loads[e.faculty] += e.duration
    for f,h in loads.items():
        if h > c.faculty[f].maximum_weekly_hours: problems.append(("Workload",f))
    return problems,score(components(c,plan),config)
