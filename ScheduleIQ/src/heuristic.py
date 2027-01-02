"""Constraint-preserving construction and simulated annealing."""
from collections import defaultdict
import random
import math
from .constraints import resources, day_components
from .chromosome import Gene

def search(c, config):
    rng = random.Random(config.seed)
    weights = (config.repeat_weight, config.balance_weight, config.gap_weight)
    best, best_cost = None, float("inf")
    # Cached resource tuples; candidate time/room pairs are always statically legal.
    res = {k:{g:tuple(resources(c.events[k],g)) for g in c.options[k]} for k in c.events}
    keys = list(c.events)
    def cost(d, entries):
        return sum(w*x for w,x in zip(weights,day_components(c,d,entries.values())))
    for attempt in range(config.restarts):
        used, plan = set(), {}
        buckets = defaultdict(dict)
        order = keys.copy()
        rng.shuffle(order)
        order.sort(key=lambda k:(len(c.options[k]),-c.events[k].duration))
        for k in order:
            e = c.events[k]
            candidates = list(c.options[k])
            rng.shuffle(candidates)
            chosen, value = None, float("inf")
            for g in candidates:
                if not used.isdisjoint(res[k][g]): continue
                b = buckets[e.division,c.day_of[g.slot]]
                base = cost(e.division,b)
                b[k] = (e,g)
                delta = cost(e.division,b)-base
                del b[k]
                # Seeded tie-breaking provides diverse feasible starting points.
                if delta < value:
                    chosen,value = g,delta
                    if delta <= 0: break
            if chosen is None: break
            plan[k] = chosen
            used.update(res[k][chosen])
            buckets[e.division,c.day_of[chosen.slot]][k]=(e,chosen)
        if len(plan) != len(keys): continue
        current = sum(cost(d,b) for (d,_),b in buckets.items())
        if current < best_cost: best,best_cost=plan.copy(),current
        if best_cost == 0: return best
        # Distribute the total local-search iterations across restarts.
        steps = max(1,config.iterations//config.restarts) if config.iterations else 0
        for i in range(steps):
            k = rng.choice(keys)
            e, old = c.events[k],plan[k]
            day = c.day_of[old.slot]
            before = buckets[e.division,day]
            original = cost(e.division,before)
            del before[k]
            used.difference_update(res[k][old])
            # Examine a bounded random subset; every accepted move is hard-feasible.
            candidates = rng.sample(c.options[k],min(18,len(c.options[k])))
            chosen, delta_best = old, float("inf")
            for g in candidates:
                if g == old or not used.isdisjoint(res[k][g]): continue
                other = buckets[e.division,c.day_of[g.slot]]
                previous = original if other is before else original+cost(e.division,other)
                other[k]=(e,g)
                after = cost(e.division,other)+(0 if other is before else cost(e.division,before))
                del other[k]
                delta = after-previous
                if delta < delta_best:
                    chosen,delta_best = g,delta
            temp = max(.15, 2.5*(1-i/max(1,steps)))
            if chosen == old or (delta_best > 0 and rng.random() >= math.exp(-delta_best/temp)):
                chosen,delta_best=old,0
            plan[k]=chosen
            buckets[e.division,c.day_of[chosen.slot]][k]=(e,chosen)
            used.update(res[k][chosen])
            current += delta_best
            if current < best_cost: best,best_cost=plan.copy(),current
            if best_cost == 0: return best
    return best
