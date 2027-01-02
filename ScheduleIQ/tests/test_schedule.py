import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.config import Config
from src.data_loader import College, DEFAULT_DATA
from src.chromosome import Gene
from src.constraints import assess, components, score
from src.optimizer import solve
from src.exact import optimize
from src.output import schedule_frame, timetable, save

class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=College()
        cls.cfg=Config()
        cls.r=solve(cls.c,cls.cfg)

    def test_complete_optimal(self):
        r=self.r; c=self.c
        self.assertEqual(r.status,"OPTIMAL")
        self.assertEqual(assess(c,r.plan),( [],0))
        self.assertEqual(len(r.plan),96)
        self.assertEqual(sum(e.duration for e in c.events.values()),112)

    def test_deterministic(self):
        self.assertEqual(solve(self.c,self.cfg).plan,self.r.plan)

    def test_lab_cannot_cross_lunch(self):
        c=self.c; k=next(k for k,e in c.events.items() if e.kind=="Lab")
        e=c.events[k]; room=next(r for r,v in c.rooms.items() if v.room_type=="Lab")
        self.assertIn("Break or boundary",c.errors(e,Gene(2,room)))
        self.assertIn("Break or boundary",c.errors(e,Gene(5,room)))

    def test_missing_and_collision(self):
        plan=self.r.plan.copy(); k1,k2=next(v for v in self.c.groups.values() if len(v)==2)
        plan[k2]=plan[k1]; errors,_=assess(self.c,plan)
        self.assertTrue(any(a in {"Faculty","Division","Room"} for a,_ in errors))
        del plan[k2]
        self.assertTrue(any(a=="Session count" for a,_ in assess(self.c,plan)[0]))

    def test_rooms(self):
        c=self.c; k=next(k for k,e in c.events.items() if e.size>36 and e.kind=="Theory")
        self.assertIn("Capacity",c.errors(c.events[k],Gene(1,"R0")))
        self.assertIn("Room type",c.errors(c.events[k],Gene(1,"R10")))
        self.assertIn("Unknown room",c.errors(c.events[k],Gene(1,"missing")))

    def test_output(self):
        df=schedule_frame(self.c,self.r.plan)
        self.assertEqual(len(df),96); self.assertEqual(df.duration_periods.sum(),112)
        self.assertEqual(timetable(self.c,self.r.plan,"division","CSE-A").shape,(6,5))
        with tempfile.TemporaryDirectory() as d:
            info=save(self.c,self.r,self.cfg,d)
            self.assertEqual(info["hard_violations"],0)
            self.assertTrue((Path(d)/"schedule.csv").exists())

    def changed(self,folder,changes):
        for name,df in self.c.tables.items():
            changes.get(name,lambda x:x)(df.copy()).to_csv(Path(folder)/f"{name}.csv",index=False)

    def test_workload_infeasible(self):
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{"faculty":lambda x:x.assign(maximum_weekly_hours=0)})
            r=solve(College(d));self.assertEqual(r.status,"INFEASIBLE");self.assertFalse(r.plan)

    def test_availability_infeasible(self):
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{"availability":lambda x:x.assign(available=0)})
            self.assertEqual(solve(College(d)).status,"INFEASIBLE")

    def test_foreign_key_validation(self):
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{"teaching_assignments":lambda x:x.assign(faculty_id="BAD")})
            with self.assertRaisesRegex(ValueError,"foreign key"): College(d)

    def test_data_drives_frequency(self):
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{"subjects":lambda x:x.assign(sessions_per_week=1)})
            c=College(d);r=solve(c)
            self.assertEqual(len(r.plan),48)
            self.assertEqual(assess(c,r.plan)[0],[])

    def test_weights(self):
        parts=dict(repeated_sessions=2,overload_periods=3,idle_periods=4)
        self.assertEqual(score(parts,Config(repeat_weight=5,balance_weight=2,gap_weight=0)),16)

    def test_exact_positive_optimum_and_proof(self):
        # With two sessions and only one teaching day, one repeated session is unavoidable.
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{
                "teaching_assignments":lambda x:x.iloc[:1],
                "timeslots":lambda x:x.iloc[:6],
                "availability":lambda x:x[x.slot_id<6],
            })
            c=College(d);cfg=Config(time_limit=5,restarts=1,iterations=0)
            p,status,_,_=optimize(c,cfg)
            self.assertEqual(status,0)
            self.assertEqual(assess(c,p,cfg),([],4))
            r=solve(c,cfg)
            self.assertEqual((r.status,r.objective,r.lower_bound),("OPTIMAL",4,4))

    def test_exact_infeasible_collision(self):
        # Two courses for one division with different instructors, both available only in slot zero.
        with tempfile.TemporaryDirectory() as d:
            self.changed(d,{
                "teaching_assignments":lambda x:x.iloc[[0,2]],
                "subjects":lambda x:x.assign(sessions_per_week=1),
                "timeslots":lambda x:x.iloc[:2],
                "availability":lambda x:x[x.slot_id<2].assign(available=lambda v:(v.slot_id==0).astype(int)),
            })
            c=College(d)
            self.assertEqual(c.issues,[])
            r=solve(c,Config(time_limit=5,restarts=1,iterations=0))
            self.assertEqual((r.status,r.method),("INFEASIBLE","MILP"))

if __name__=="__main__": unittest.main()
