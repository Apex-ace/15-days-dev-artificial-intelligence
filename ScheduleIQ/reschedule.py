"""Minimum-disruption rescheduling with closures, unavailability and pinned sessions.
A feasible unchanged-session repair reaches a rigorous lower bound when only forced
changes are needed; otherwise a sparse integer assignment model searches for optimum.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from src.data_loader import College
from src.chromosome import Gene,occupied
from src.constraints import resources,assess
from src.export import schedule_frame

def read_plan(c,path):
    data=pd.read_csv(path)
    if not {"session_id","slot","room"}<=set(data) or data.session_id.duplicated().any():raise ValueError("Invalid reference schedule columns or duplicate IDs")
    slots=pd.to_numeric(data.slot,errors="raise")
    if not np.isfinite(slots).all() or (slots%1!=0).any():raise ValueError("Reference slots must be finite integers")
    plan={r.session_id:Gene(int(r.slot),str(r.room)) for r in data.itertuples()}
    if assess(c,plan)[0]:raise ValueError("Reference schedule must be complete and conflict-free under original constraints")
    return plan

def allowed_options(c,rules):
    if not isinstance(rules,dict) or set(rules)-{"room_closures","faculty_unavailable","pinned"}:raise ValueError("Unknown rule")
    closed=set();unavailable=set();pinned={}
    for rows,ref,field,target in ((rules.get("room_closures",[]),c.rooms,"room",closed),
                                 (rules.get("faculty_unavailable",[]),c.faculty,"faculty",unavailable)):
        for r in rows:
            if r[field] not in ref or not isinstance(r["slots"],list) or any(type(t) is not int or t not in c.slots for t in r["slots"]):raise ValueError(f"Invalid {field} closure")
            target.update((r[field],t) for t in r["slots"])
    for r in rules.get("pinned",[]):
        k=r["session_id"]
        if k not in c.events or k in pinned or type(r["slot"]) is not int or r["slot"] not in c.slots or r["room"] not in c.rooms:raise ValueError("Invalid or duplicate pinned session")
        pinned[k]=Gene(r["slot"],r["room"])
    opts={}
    for k,e in c.events.items():
        opts[k]=tuple(g for g in c.options[k] if (k not in pinned or pinned[k]==g) and
                      all((g.room,t) not in closed and (e.faculty,t) not in unavailable for t in occupied(e,g)))
    return opts

def valid(c,plan,opts):
    return set(plan)==set(c.events) and not assess(c,plan)[0] and all(g in opts[k] for k,g in plan.items())

def greedy(c,reference,opts):
    plan={};used=set()
    for k in sorted(c.events,key=lambda k:(len(opts[k])!=1,reference[k] not in opts[k],len(opts[k]))):
        e=c.events[k];old=reference[k]
        candidates=sorted(opts[k],key=lambda g:(g!=old,g.slot!=old.slot,abs(g.slot-old.slot),g.room))
        for g in candidates:
            res=tuple(resources(e,g))
            if used.isdisjoint(res):
                plan[k]=g;used.update(res);break
        else:return None
    return plan if valid(c,plan,opts) else None

def repair(c,reference,rules,time_limit=15):
    if not math.isfinite(time_limit) or time_limit<=0:raise ValueError("Positive finite time limit required")
    if assess(c,reference)[0]:raise ValueError("Reference schedule is invalid")
    opts=allowed_options(c,rules)
    forced=sum(reference[k] not in opts[k] for k in c.events)
    def report(status,plan=None,reason="",bound=None):
        changed=[{"session_id":k,"previous_slot":reference[k].slot,"previous_room":reference[k].room,"new_slot":plan[k].slot,"new_room":plan[k].room}
                 for k in reference if plan is not None and reference[k]!=plan[k]]
        return plan,{"status":status,"reason":reason,"forced_change_lower_bound":forced,
                     "changed_sessions":len(changed) if plan is not None else None,"changes":changed,
                     "lower_bound":bound,"hard_violations":0 if plan is not None else None}
    empty=[k for k in opts if not opts[k]]
    if empty:return report("INFEASIBLE",reason="No legal placement for "+", ".join(empty))
    incumbent=greedy(c,reference,opts)
    if incumbent is not None and sum(incumbent[k]!=reference[k] for k in reference)==forced:
        return report("OPTIMAL",incumbent,"Feasible solution reaches forced-change lower bound",forced)
    decisions=[];rows=[];cols=[];row_for={};lb=[];ub=[]
    costs=[]
    for k,e in c.events.items():
        r=len(lb);lb.append(1);ub.append(1)
        for g in opts[k]:
            j=len(decisions);decisions.append((k,g));costs.append(int(g!=reference[k]))
            rows.append(r);cols.append(j)
            for resource in resources(e,g):
                if resource not in row_for:
                    row_for[resource]=len(lb);lb.append(0);ub.append(1)
                rows.append(row_for[resource]);cols.append(j)
    incumbent_cost=sum(incumbent[k]!=reference[k] for k in reference) if incumbent is not None else None
    if incumbent_cost is not None:
        r=len(lb);lb.append(0);ub.append(incumbent_cost-1)
        for j,cost in enumerate(costs):
            if cost:rows.append(r);cols.append(j)
    A=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(lb),len(decisions))).tocsc()
    solution=milp(np.asarray(costs,dtype=float),integrality=np.ones(len(decisions),dtype=np.uint8),
                  bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),
                  options={"time_limit":time_limit,"mip_rel_gap":0.0})
    candidate=None
    if solution.x is not None:
        picked=[item for item,v in zip(decisions,solution.x) if v>.5]
        possible=dict(picked)
        if len(picked)==len(c.events) and valid(c,possible,opts):candidate=possible
    if candidate is not None and (incumbent is None or sum(candidate[k]!=reference[k] for k in reference)<incumbent_cost):
        incumbent=candidate
    if incumbent is not None:
        cost=sum(incumbent[k]!=reference[k] for k in reference)
        proven=cost==forced or solution.status==2 or (solution.status==0 and candidate is not None and candidate==incumbent)
        return report("OPTIMAL" if proven else "FEASIBLE",incumbent,str(solution.message),cost if proven else forced)
    return report("INFEASIBLE" if solution.status==2 else "NO_FEASIBLE_SOLUTION",reason=str(solution.message),bound=forced)

def main():
    p=argparse.ArgumentParser();p.add_argument("--reference",type=Path,required=True);p.add_argument("--rules",type=Path,required=True);p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path,default=Path("rescheduled"));p.add_argument("--time-limit",type=float,default=15)
    a=p.parse_args();c=College(a.data) if a.data else College()
    plan,report=repair(c,read_plan(c,a.reference),json.loads(a.rules.read_text()),a.time_limit)
    a.output.mkdir(parents=True,exist_ok=True);target=a.output/"schedule.csv"
    if plan is not None:schedule_frame(c,plan).to_csv(target,index=False)
    elif target.exists():target.unlink()
    (a.output/"changes.json").write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!="changes"},indent=2))
if __name__=="__main__":main()
