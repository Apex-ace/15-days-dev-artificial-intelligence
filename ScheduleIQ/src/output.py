"""Export validated results and produce human-readable resource timetables."""
from dataclasses import asdict
from pathlib import Path
import json
import pandas as pd
from .constraints import assess

def schedule_frame(c,plan):
    issues,_=assess(c,plan)
    if issues: raise ValueError(f"Cannot export invalid schedule: {issues[:3]}")
    rows=[]
    for k,g in plan.items():
        e=c.events[k]; s=c.slots[g.slot]
        rows.append(dict(session_id=k,division_id=e.division,subject_id=e.subject,
                         subject_name=c.subjects[e.subject].subject_name,
                         faculty_id=e.faculty,faculty_name=c.faculty[e.faculty].faculty_name,
                         room_id=g.room,room_name=c.rooms[g.room].room_name,
                         room_capacity=c.rooms[g.room].capacity,student_count=e.size,
                         subject_type=e.kind,weekday=s.weekday,period=s.period,
                         slot_id=g.slot,start_time=s.start_time,
                         end_time=c.slots[g.slot+e.duration-1].end_time,duration_periods=e.duration))
    return pd.DataFrame(rows).sort_values(["slot_id","division_id","subject_id"]).reset_index(drop=True)

def timetable(c,plan,resource,identifier):
    if resource not in {"division","faculty","room"}: raise ValueError("Invalid resource")
    frame=pd.DataFrame("",index=range(1,max(len(d) for d in c.days.values())+1),columns=list(c.days))
    for k,g in plan.items():
        e=c.events[k]
        if (g.room if resource=="room" else getattr(e,resource))!=identifier: continue
        for t in range(g.slot,g.slot+e.duration):
            s=c.slots[t]
            frame.loc[s.period,s.weekday]=f"{c.subjects[e.subject].subject_name} | {e.division} | {g.room}"
    frame.index.name="Period"
    return frame

def metrics(c,result,config):
    return dict(status=result.status,method=result.method,objective=result.objective,
                lower_bound=result.lower_bound,penalties=result.penalties,
                hard_violations=0 if result.plan else None,required_sessions=len(c.events),
                scheduled_sessions=len(result.plan),required_periods=sum(e.duration for e in c.events.values()),
                scheduled_periods=sum(c.events[k].duration for k in result.plan),
                elapsed_seconds=round(result.elapsed_seconds,4),issues=result.issues,config=asdict(config))

def save(c,result,config,folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    target=folder/"schedule.csv"
    if result.plan:
        schedule_frame(c,result.plan).to_csv(target,index=False)
    elif target.exists():
        target.unlink()
    info=metrics(c,result,config)
    (folder/"metrics.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    return info
