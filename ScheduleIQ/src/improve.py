"""Improve a feasible incumbent without ever accepting a hard-constraint violation."""
import random
from .constraints import assess,resources

def improve(c,plan,iterations=300,seed=42,repeat_weight=4):
    if iterations<0: raise ValueError("iterations must be nonnegative")
    plan=plan.copy()
    errors,cost=assess(c,plan,repeat_weight)
    if errors: return plan,errors,cost
    used={r for k,g in plan.items() for r in resources(c.events[k],g)}
    rng=random.Random(seed); keys=list(plan)
    for _ in range(iterations):
        k=rng.choice(keys); e=c.events[k]; old=plan[k]
        used.difference_update(resources(e,old))
        chosen=old
        for g in rng.sample(c.options[k],min(15,len(c.options[k]))):
            if g==old or not used.isdisjoint(resources(e,g)): continue
            plan[k]=g
            issues,new_cost=assess(c,plan,repeat_weight)
            if not issues and new_cost<cost:
                chosen,cost=g,new_cost
                break
        plan[k]=chosen;used.update(resources(e,chosen))
    errors,final=assess(c,plan,repeat_weight)
    assert not errors and final==cost
    return plan,errors,cost
