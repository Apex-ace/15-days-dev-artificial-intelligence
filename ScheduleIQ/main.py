"""Run ScheduleIQ from the command line."""
import argparse
import json
from pathlib import Path
from src.data_loader import College, DEFAULT_DATA
from src.config import Config
from src.optimizer import solve
from src.output import save

def main():
    p=argparse.ArgumentParser(description="Constraint-based college timetable optimization")
    p.add_argument("--data",type=Path,default=DEFAULT_DATA)
    p.add_argument("--output",type=Path,default=Path("outputs"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--restarts",type=int,default=12)
    p.add_argument("--iterations",type=int,default=12000)
    p.add_argument("--time-limit",type=float,default=15,help="MILP fallback time limit in seconds")
    p.add_argument("--repeat-weight",type=int,default=4)
    p.add_argument("--balance-weight",type=int,default=3)
    p.add_argument("--gap-weight",type=int,default=1)
    a=p.parse_args()
    try:
        c=College(a.data)
        config=Config(a.repeat_weight,a.balance_weight,a.gap_weight,a.seed,a.restarts,a.iterations,a.time_limit)
        r=solve(c,config)
        print(json.dumps(save(c,r,config,a.output),indent=2))
        return 0 if r.plan else 2
    except (ValueError,OSError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    raise SystemExit(main())
