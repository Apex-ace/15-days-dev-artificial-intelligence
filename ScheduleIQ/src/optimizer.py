"""Public optimizer API: hard validation, feasible search, exact proof/fallback."""
from dataclasses import dataclass, field
from time import perf_counter
from .config import Config
from .constraints import assess,components
from .heuristic import search
from .exact import optimize

@dataclass
class Result:
    status: str
    plan: dict = field(default_factory=dict)
    objective: int | None = None
    penalties: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    elapsed_seconds: float = 0.0
    method: str = ""
    lower_bound: float | None = None

def solve(college,config=Config()):
    start=perf_counter()
    def finish(status,plan=None,method="",issues=None,bound=None):
        if plan is not None:
            errors,value=assess(college,plan,config)
            if errors:
                raise RuntimeError(f"Internal validation failed: {errors[:5]}")
            return Result(status,plan,value,components(college,plan),[],perf_counter()-start,method,bound)
        return Result(status,issues=issues or [],elapsed_seconds=perf_counter()-start,method=method,lower_bound=bound)
    if college.issues:
        return finish("INFEASIBLE",method="precheck",issues=college.issues)
    plan=search(college,config)
    value=None
    if plan is not None:
        errors,value=assess(college,plan,config)
        if errors: raise RuntimeError(f"Invalid heuristic schedule: {errors[:5]}")
        if value==0:
            return finish("OPTIMAL",plan,"constraint search (zero lower bound)",bound=0)
    candidate,status,message,bound=optimize(college,config,value)
    if candidate is not None:
        errors,cost=assess(college,candidate,config)
        if not errors and (value is None or cost<value):
            plan,value=candidate,cost
    if plan is not None:
        # Infeasibility of the strictly-better problem proves the incumbent is optimal.
        proven=value==0 or status==2 or (status==0 and candidate is not None and not assess(college,candidate,config)[0] and assess(college,candidate,config)[1]==value)
        return finish("OPTIMAL" if proven else "FEASIBLE",plan,"constraint search + MILP",
                      bound=value if proven else (max(0,min(value,float(bound))) if bound is not None else 0))
    return finish("INFEASIBLE" if status==2 else "NO_FEASIBLE_SOLUTION",method="MILP",issues=[message])
