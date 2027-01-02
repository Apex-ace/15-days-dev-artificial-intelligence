"""Validate all seven relational tables and compile legal placements."""
from collections import Counter, defaultdict
from pathlib import Path
from datetime import time
import pandas as pd
from generate_data import SCHEMA
from .chromosome import Session, Gene

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
NUMERIC = {"maximum_weekly_hours", "semester", "student_count", "sessions_per_week",
           "duration_periods", "capacity", "slot_id", "period", "available"}

class College:
    def __init__(self, folder=DEFAULT_DATA):
        self.tables = {}
        for name, fields in SCHEMA.items():
            columns = fields.split()
            df = pd.read_csv(Path(folder) / f"{name}.csv", dtype=str, keep_default_na=False)
            if set(columns) - set(df) or df.empty:
                raise ValueError(f"Missing rows or columns in {name}")
            df = df[columns].apply(lambda x: x.str.strip())
            if (df == "").any().any():
                raise ValueError(f"Blank field in {name}")
            for col in NUMERIC.intersection(columns):
                v = pd.to_numeric(df[col], errors="coerce")
                if v.isna().any() or not ((v % 1 == 0) & (v >= (0 if col in {"slot_id", "available", "maximum_weekly_hours"} else 1))).all():
                    raise ValueError(f"Invalid integer: {name}.{col}")
                df[col] = v.astype(int)
            if df.duplicated(columns[:2 if name == "availability" else 1]).any():
                raise ValueError(f"Duplicate key in {name}")
            self.tables[name] = df
        for name in ("faculty", "rooms", "subjects", "divisions", "timeslots"):
            setattr(self, "slots" if name == "timeslots" else name,
                    {r[0]: r for r in self.tables[name].itertuples(index=False)})
        self.slots = dict(sorted(self.slots.items()))
        if list(self.slots) != list(range(len(self.slots))):
            raise ValueError("Slot IDs must be consecutive starting at zero")
        self.days = defaultdict(list)
        for t, s in self.slots.items():
            try:
                a, b = time.fromisoformat(s.start_time), time.fromisoformat(s.end_time)
            except ValueError as exc:
                raise ValueError(f"Invalid time in slot {t}") from exc
            if a.second or b.second or a.microsecond or b.microsecond or (b.hour*60+b.minute)-(a.hour*60+a.minute) != 60:
                raise ValueError("Each period must span exactly one hour")
            prior = self.days[s.weekday]
            if s.period != len(prior) + 1 or (prior and (prior[-1] != t-1 or time.fromisoformat(self.slots[prior[-1]].end_time) > a)):
                raise ValueError("Days must be contiguous with consecutive, non-overlapping periods")
            prior.append(t)
        self.day_of = {t: s.weekday for t,s in self.slots.items()}
        self.free = set()
        seen = set()
        for a in self.tables["availability"].itertuples(index=False):
            if a.faculty_id not in self.faculty or a.slot_id not in self.slots or a.available not in (0,1):
                raise ValueError("Invalid availability reference or flag")
            seen.add((a.faculty_id,a.slot_id))
            if a.available:
                self.free.add((a.faculty_id,a.slot_id))
        if seen != {(f,t) for f in self.faculty for t in self.slots}:
            raise ValueError("Availability must cover every faculty/slot pair")
        if any(r.room_type not in {"Lab","Theory"} for r in self.rooms.values()) or any(s.subject_type not in {"Lab","Theory"} for s in self.subjects.values()):
            raise ValueError("Room/subject types must be Theory or Lab")
        self.events, self.options, self.groups = {}, {}, {}
        self.division_hours, self.faculty_hours = Counter(), Counter()
        self.issues = []
        pairs = set()
        for a in self.tables["teaching_assignments"].itertuples(index=False):
            if a.faculty_id not in self.faculty or a.subject_id not in self.subjects or a.division_id not in self.divisions:
                raise ValueError(f"Broken foreign key: {a.assignment_id}")
            s, d, f = self.subjects[a.subject_id], self.divisions[a.division_id], self.faculty[a.faculty_id]
            if s.department != d.department or f.department != s.department:
                raise ValueError(f"Department mismatch: {a.assignment_id}")
            pair = (a.division_id,a.subject_id)
            if pair in pairs:
                raise ValueError(f"Duplicate division/subject teaching assignment: {pair}")
            pairs.add(pair)
            e = Session(a.faculty_id,a.division_id,a.subject_id,s.subject_type,s.duration_periods,d.student_count)
            opts = tuple(Gene(t,r) for t in self.slots for r in self.rooms if not self.errors(e,Gene(t,r)))
            if not opts:
                self.issues.append(f"{a.assignment_id}: no eligible room and contiguous available time")
            keys = []
            for i in range(s.sessions_per_week):
                k = f"{a.assignment_id}-{i}"
                self.events[k], self.options[k] = e, opts
                keys.append(k)
                self.faculty_hours[e.faculty] += e.duration
                self.division_hours[e.division] += e.duration
            self.groups[a.assignment_id] = keys
        for f,h in self.faculty_hours.items():
            if h > self.faculty[f].maximum_weekly_hours or h > sum((f,t) in self.free for t in self.slots):
                self.issues.append(f"{f}: required {h} hours exceeds workload or availability")
        for d,h in self.division_hours.items():
            if h > len(self.slots):
                self.issues.append(f"{d}: required {h} periods exceeds timetable capacity")

    def errors(self,e,g):
        if not isinstance(g,Gene) or not isinstance(g.slot,int):
            return ["Invalid placement"]
        errors = []
        room = self.rooms.get(g.room)
        if room is None:
            errors.append("Unknown room")
        else:
            if room.capacity < e.size: errors.append("Capacity")
            if room.room_type != e.kind: errors.append("Room type")
        for t in range(g.slot,g.slot+e.duration):
            if t not in self.slots or (t > g.slot and (
                self.day_of[t] != self.day_of.get(t-1) or
                self.slots[t].start_time != self.slots[t-1].end_time)):
                errors.append("Break or boundary")
                break
            if (e.faculty,t) not in self.free: errors.append("Unavailable")
        return errors
