"""Sparse mixed-integer model with grouped interchangeable sessions."""
from collections import defaultdict
from math import ceil
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from .constraints import resources
from .chromosome import occupied

def optimize(c,config,incumbent_cost=None):
    objective, upper, lower = [], [], []
    row_ids, col_ids, data, lbound, ubound = [], [], [], [], []
    def var(weight=0,limit=1):
        i=len(objective); objective.append(weight); upper.append(limit); lower.append(0); return i
    def constraint(terms,lo=-np.inf,hi=np.inf):
        i=len(lbound)
        for j,v in terms:
            row_ids.append(i); col_ids.append(j); data.append(v)
        lbound.append(lo); ubound.append(hi)
    resource_terms, repeat_terms, load_terms, presence = (defaultdict(list) for _ in range(4))
    decisions={}
    for group,keys in c.groups.items():
        k=keys[0]; e=c.events[k]
        entries=[]
        for g in c.options[k]:
            j=var(); entries.append((j,g))
            day=c.day_of[g.slot]
            for r in resources(e,g): resource_terms[r].append((j,1))
            repeat_terms[e.division,e.subject,day].append((j,1))
            load_terms[e.division,day].append((j,e.duration))
            for t in occupied(e,g): presence[e.division,t].append((j,1))
        decisions[group]=entries
        constraint([(j,1) for j,_ in entries],len(keys),len(keys))
    for terms in resource_terms.values(): constraint(terms,hi=1)
    for terms in repeat_terms.values():
        j=var(config.repeat_weight,len(terms))
        constraint(terms+[(j,-1)],hi=1)
    for (d,day),terms in load_terms.items():
        j=var(config.balance_weight,len(c.days[day]))
        constraint(terms+[(j,-1)],hi=ceil(c.division_hours[d]/len(c.days)))
    if config.gap_weight:
        for d in c.division_hours:
            for day,slots in c.days.items():
                y={}
                for t in slots:
                    y[t]=var()
                    constraint(presence[d,t]+[(y[t],-1)],0,0)
                for i,t in enumerate(slots[1:-1],1):
                    gap=var(config.gap_weight)
                    for left in slots[:i]:
                        for right in slots[i+1:]:
                            constraint([(y[left],1),(y[right],1),(y[t],-1),(gap,-1)],hi=1)
    # If a feasible incumbent is provided, seek a strictly better integer score.
    if incumbent_cost is not None:
        constraint([(j,w) for j,w in enumerate(objective) if w],hi=incumbent_cost-1)
    matrix=coo_matrix((data,(row_ids,col_ids)),shape=(len(lbound),len(objective))).tocsc()
    solution=milp(c=np.asarray(objective,dtype=float),integrality=np.ones(len(objective),dtype=np.uint8),
                  bounds=Bounds(lower,upper),constraints=LinearConstraint(matrix,lbound,ubound),
                  options={"time_limit":config.time_limit,"mip_rel_gap":0.0})
    plan=None
    if solution.x is not None:
        plan={}
        for group,entries in decisions.items():
            picked=[g for j,g in entries if solution.x[j]>.5]
            keys=c.groups[group]
            if len(picked)!=len(keys):
                plan=None; break
            plan.update(zip(keys,picked))
    bound=getattr(solution,"mip_dual_bound",None)
    return plan,int(solution.status),str(solution.message),bound
