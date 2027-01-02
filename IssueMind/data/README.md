# IssueMind data

The two original synthetic CSVs are unchanged. No GitHub or personal data was collected.

- issues.csv: 500 rows, 10 fictional repositories. Each scenario has four reports in one duplicate group and a separate singleton report. Fields: issue_id, repository, title, description, category, status, created_at, duplicate_group.
- duplicate_pairs.csv: 600 directed pairs, 300 positive and 300 negative, from 100 query records. Fields: issue_a, issue_b, is_duplicate.

The model uses title/description text only. Existing group labels expand each query to all other candidates in its repository. Repository controls candidate scope and disjoint training/validation/test partitioning. The expanded benchmark has 49 candidates per query (three true duplicates). The original generator is included; running it overwrites the source tables. All data are synthetic and share templates.
