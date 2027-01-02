"""Run the original GA with multiple seeds, refine and export only valid results."""
import argparse,json
from pathlib import Path
from src.data_loader import College
from src.genetic_algorithm import evolve
from src.constraints import assess
from src.improve import improve
from src.export import schedule_frame

def run(data=None,size=12,generations=10,restarts=3,iterations=300,seed=42,repeat_weight=4):
    if restarts<1: raise ValueError("restarts must be positive")
    c=College(data) if data else College()
    candidates=[]
    for offset in range(restarts):
        p,errors,history,_=evolve(c,size,generations,seed=seed+offset,repeat_weight=repeat_weight)
        _,cost=assess(c,p,repeat_weight)
        candidates.append((len(errors),cost,p))
    hard,baseline,plan=min(candidates,key=lambda item:item[:2])
    plan,errors,final=improve(c,plan,iterations,seed,repeat_weight)
    return c,plan,{"status":"FEASIBLE" if not errors else "NO_FEASIBLE_SOLUTION",
        "seed":seed,"hard_violations":len(errors),"soft_before_refinement":baseline,
        "soft_after_refinement":final,"required_sessions":len(c.events),
        "scheduled_sessions":len(plan),"restarts":restarts,
        "optimality_proven":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path);p.add_argument("--output",type=Path,default=Path("outputs"))
    p.add_argument("--seed",type=int,default=42);p.add_argument("--restarts",type=int,default=3)
    p.add_argument("--iterations",type=int,default=300);p.add_argument("--repeat-weight",type=int,default=4)
    a=p.parse_args();c,plan,report=run(a.data,restarts=a.restarts,iterations=a.iterations,seed=a.seed,repeat_weight=a.repeat_weight)
    a.output.mkdir(parents=True,exist_ok=True)
    target=a.output/"schedule.csv"
    if report["status"]=="FEASIBLE": schedule_frame(c,plan,a.repeat_weight).to_csv(target,index=False)
    elif target.exists(): target.unlink()
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
