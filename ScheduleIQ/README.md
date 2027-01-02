# ScheduleIQ

College timetable optimizer. This is a constraint optimization problem, not a supervised ML model: the seven CSV tables specify resources and requirements, not target labels.

## Run

Python 3.10+.

```sh
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

The CLI writes `outputs/schedule.csv` and `outputs/metrics.json`. Specify `--data path/to/data --output path/to/results` to run modified inputs. Use `python main.py --help` for all parameters. Optional minimal UI: `pip install -r requirements-ui.txt`, then `streamlit run app.py`. No HTML files are required.

## Model

Each required weekly teaching session receives exactly one start slot and room. Its full duration must occupy contiguous hourly slots in the same day without crossing a break. Faculty availability, weekly workload, matching room type, room capacity, and non-overlapping faculty/division/room occupancy are mandatory. Data IDs and relations are validated before solving. All seven original input files are preserved.

The optimization minimizes:
- repeated sessions of the same division/subject on one day (weight 4);
- division daily teaching periods above ceil(required weekly periods / number of teaching days) (weight 3);
- unused teaching periods between the first and last occupied period in a division/day (weight 1; lunch itself is not a period).

All weights are nonnegative integers and configurable. Constraint-preserving randomized construction and local search return a feasible incumbent; a sparse SciPy/HiGHS mixed-integer model searches for improvement or feasibility when needed. A validated zero-cost plan reaches the global lower bound; a strictly-better infeasible MILP also proves optimality. Otherwise a validated incumbent is FEASIBLE, not necessarily optimal. INFEASIBLE denotes proven impossibility; NO_FEASIBLE_SOLUTION means no plan was found within the MILP limit or the solver stopped without proof. The limit applies to the MILP stage; the heuristic has a separate fixed iteration/restart budget. Invalid schedules are never exported.

## Source files

- `src/data_loader.py`: CSV schema, foreign keys, workload and legal placements
- `src/chromosome.py`: session and placement structures
- `src/config.py`: shared optimizer parameters
- `src/constraints.py`: independent hard validator and objective
- `src/heuristic.py`: feasible placement search and local improvement
- `src/exact.py`: integer optimization and optimality/infeasibility checks
- `src/optimizer.py`: orchestration and solver status
- `src/output.py`: validated CSV, metrics and resource timetable generation
- `main.py` and `app.py`: CLI and optional Streamlit entry points
- `generate_data.py`: original synthetic data generator (overwrites input CSVs)
- `tests/test_schedule.py`: integration and constraint tests

The supplied data is fictional; institutional requirements such as room preferences, maximum consecutive teaching hours, and instructor substitutions are not specified or modeled. The optional UI has not been runtime-tested.
