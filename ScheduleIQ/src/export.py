"""Export a complete conflict-free timetable from the original GA."""
import pandas as pd
from .constraints import assess

def schedule_frame(college, plan, repeat_weight=4):
    errors, cost = assess(college, plan, repeat_weight)
    if errors:
        raise ValueError(f"Cannot export a timetable with {len(errors)} hard violations.")
    rows = []
    for k,g in plan.items():
        e = college.events[k]
        s = college.slots[g.slot]
        end = college.slots[g.slot + e.duration - 1]
        rows.append({"session_id": k, "division": e.division, "subject": e.subject,
                     "faculty": e.faculty, "room": g.room, "weekday": s.weekday,
                     "slot": g.slot, "start": s.start_time, "end": end.end_time,
                     "duration": e.duration})
    return pd.DataFrame(rows).sort_values(["slot", "division"]).reset_index(drop=True)
