# Contributing to CropSuggest

Welcome to the **crop recommendation** project. Follow a soil and weather record through a decision tree to see which crop label it predicts. This exercise illustrates how a classifier learns associations in agricultural data. We welcome code, analysis, design, documentation and testing across topics and projects. **Your pull request is your submission.**

[Project guide](README.md) · [Dataset notes](data/DATASET.md) · [Notebook](notebooks/CropSuggest.ipynb)

## Development environment

Fork the [domain repository](https://github.com/jitacm/15-days-dev-artificial-intelligence) with GitHub's Fork button. Replace YOUR-USERNAME with your account name.

```bash
git clone https://github.com/YOUR-USERNAME/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence/CropSuggest
git remote add upstream https://github.com/jitacm/15-days-dev-artificial-intelligence.git
git switch -c feature/cropsuggest-feature-importance
```

Use a lowercase branch prefix such as `feature/`, `fix/`, `docs/` or `test/`, then the project name and a short hyphenated description. The example branch illustrates the naming pattern.

Use Python 3.10 or later. Create the environment with `python -m venv .venv` (or `python3 -m venv .venv` on Linux or macOS).

| Shell | Activate |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Linux or macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
```

## Understand the baseline

Start with `python main.py` and the [worked example](README.md#example-input-and-output). Open `python -m notebook notebooks/CropSuggest.ipynb` to see record counts by crop.

| Change | Start here | Keep in mind |
|---|---|---|
| Data | `src/load_data.py` | Seven field measurements feed the model. |
| Training | `src/train.py` | Decision tree uses 1760 training records. |
| Prediction | `src/predict.py` | Keep input order consistent between the notebook and terminal. |
| User interaction | `main.py` | Enter the seven readings in the order shown. N, P and K follow the source scale. |

## Contribution opportunities

These are proposed changes. The paths are suggestions, including new test files. Each acceptance check describes an observable outcome to include in review.

### Beginner

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Data preprocessing | **Nutrient audit** — Locate negative or missing N, P and K values. | `src/load_data.py` | A negative phosphorus fixture reports the correct row. |
| Exploratory data analysis | **Crop coverage** — Summarise the records available for each crop. | `notebooks/CropSuggest.ipynb` | All 22 crop counts reconcile with the CSV. |
| Exploratory data analysis | **Rainfall spread** — Compare rainfall quartiles by crop label. | `notebooks/CropSuggest.ipynb` | Units are mm and no collection period is assumed. |
| Data visualization | **Soil acidity plot** — Show pH distributions for selected crops. | `notebooks/CropSuggest.ipynb` | Axis labels identify pH and the chosen crops. |
| Data visualization | **Humidity profile** — Chart relative humidity by crop group. | `notebooks/CropSuggest.ipynb` | Percent units and sample sizes are visible. |
| User interface | **Input range checks** — Handle humidity outside zero to 100 percent. | `main.py` | A value of 105 triggers a retry. |
| Testing | **Parameter order tests** — Check the mapping of the three soil nutrients. | `tests/test_cropsuggest.py` | Distinct N, P and K values reach the correct columns. |
| Documentation | **Field glossary** — Explain which units are documented and which are unknown. | `README.md` | No nutrient scale or rainfall period is invented. |
| Code quality | **Separate prompt metadata** — Associate labels, units and keys in a single structure. | `main.py` | Seven prompts align with training columns. |

### Intermediate

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Data preprocessing | **Outlier flags** — Identify unusual readings within training crop groups. | `src/load_data.py` | Flagged rows remain in raw data and have a stated reason. |
| Data preprocessing | **Missing readings** — Fit an imputer on training observations for comparison. | `src/train.py` | Holdout changes do not affect learned fill values. |
| Feature engineering | **Nutrient balance** — Compare an N to P ratio against the raw baseline. | `src/train.py` | Zero phosphorus cannot create infinite values. |
| Feature engineering | **Environmental interaction** — Explore temperature times humidity as a model feature. | `src/train.py` | The derived column uses no crop labels. |
| Data visualization | **Feature importance** — Plot the seven tree importance scores. | `notebooks/CropSuggest.ipynb` | Bars match the fitted model and include a noncausal interpretation. |
| Data visualization | **Decision path** — Render a shallow view of the fitted tree. | `notebooks/CropSuggest.ipynb` | Visible nodes use field names and thresholds. |
| Data visualization | **Correlation chart** — Compare the numeric training columns. | `notebooks/CropSuggest.ipynb` | The seven by seven plot excludes coded targets. |
| Data visualization | **Nutrient comparison** — Display training medians of N, P and K by crop. | `notebooks/CropSuggest.ipynb` | The legend distinguishes the three source ratios. |
| Exploratory data analysis | **Temperature overlap** — Find crop groups with overlapping recorded temperatures. | `notebooks/CropSuggest.ipynb` | A reported overlap can be verified from source ranges. |
| Machine learning | **Crop confusion** — Show which crop labels the tree interchanges. | `src/train.py` | The labelled table covers every test row. |
| Machine learning | **Per-crop report** — Compute recall and support for each label. | `src/train.py` | All classes appear even when a prediction is missing. |
| User interface | **Field file input** — Load readings from a local CSV with named headers. | `main.py` | Reordered columns work and missing fields are identified. |
| User interface | **Educational export** — Write model output and inputs to a local report. | `main.py` | The report includes units and the agricultural caution. |
| Testing | **Boundary tests** — Exercise extreme pH and humidity entries. | `tests/test_cropsuggest.py` | Tests distinguish valid boundaries from invalid inputs. |
| Performance | **Tree size report** — Measure node count and prediction time at several depths. | `src/train.py` | All trials use the same number of input rows. |

### Advanced

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Machine learning | **Forest comparison** — Compare seeded forest and tree classifiers. | `src/train.py` | Scores and seeds are recorded on the same holdout. |
| Machine learning | **Neighbour comparison** — Train KNN with fold-local scaling. | `src/train.py` | Validation never fits a scaler on held-out data. |
| Machine learning | **Pruning study** — Select a pruning parameter on training folds. | `src/train.py` | Document tree depth before and after pruning. |
| Machine learning | **Multiple labels** — Present ranked model alternatives for uncertain leaves. | `src/train.py` | Tied scores have stable ordering and no advice claims. |
| Data preprocessing | **Seasonal records** — Evaluate a separate licensed dataset with recorded seasons. | `src/load_data.py` | No season is inferred from an undated row. |
| Machine learning | **Regional validation** — Evaluate transfer using a source with region identifiers. | `src/train.py` | Training and evaluation regions are disjoint and attributed. |

## Coding and documentation standards

- Follow [PEP 8](https://peps.python.org/pep-0008/). Use four spaces, descriptive snake_case names and short functions. Document measurement units, shapes and return types where they matter.
- Separate file reading, estimator fitting and user interaction. Keep code paths relative to the project. Use CPU-friendly Python tools and document new dependencies.
- Explain the reason for a transformation. Update the example when a prompt or output changes. Use relative Markdown links, descriptive plot labels and text alternatives for visuals.
- Keep experiments reproducible from a fresh notebook kernel. Remove stale outputs, private paths and scratch cells before review.

## Dataset handling and machine learning

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) · Atharva Ingle, Kaggle · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) with a copy in `data/Apache-2.0.txt`.

Preserve the original CSV. Document attribution, permission, schema changes and transformations for additional data. Use `data/processed/` for derived files. Never commit sensitive examples or local environments.

Exclude crop labels and any summaries computed from test crops when building input features. Split before fitting preprocessing. Use seed 42 for the baseline and record any other seeds. Select parameters on training folds, then evaluate on untouched rows. Compare against **Accuracy: 97.95%** on the same 440 test rows. Explain differences in data, metric and runtime even when performance falls. Educational prediction only. Consult a local agricultural expert before farming decisions.

## Testing requirements

1. Run `python main.py` with the [example input](README.md#example-input-and-output). Record the interpreter and library versions.
2. Enter a nonnumeric pH. The process should stop without printing a crop label.
3. Exercise the acceptance criteria for your changes, including boundary cases. For new standard-library tests run `python -m unittest discover -s tests` once your tests directory exists.
4. Run all notebook cells from a fresh kernel. Confirm that the estimate or label and metric follow the same logic as the terminal.
5. Run `git diff --check` and inspect `git status --short`. Exclude generated model files, caches and environment paths.

## Commits and pull requests

Stage relevant paths with `git add`, inspect `git diff --cached` and use descriptive messages. Examples include `feat(cropsuggest): add feature importance` and `docs(cropsuggest): explain accuracy`.

Push with `git push -u origin HEAD`. Open a pull request from your fork to the upstream default branch. Mention CropSuggest in the title and link related issues. Explain the behaviour before and after the change. Respond to review comments with commits on the same branch.

### Pull request template

```markdown
## CropSuggest changes
What changed and why?

## Related issues
Links and context

## Verification
Commands, sample input, expected and observed results

## Data and evaluation
Source permissions, split, metric, seed and any limitations
```

### Review checklist

- [ ] The affected terminal flow or notebook runs from a clean environment.
- [ ] Acceptance checks include evidence and a relevant edge case.
- [ ] The raw table is intact and any new data has attribution.
- [ ] Training and evaluation stay separate.
- [ ] Documentation and dependencies reflect the change.
- [ ] The diff contains no secrets, local caches or trained artifacts.

## Issue reporting

Search [existing issues](https://github.com/jitacm/15-days-dev-artificial-intelligence/issues) for related work and add context where useful. Include the project name in the title. Use public, reproducible examples. Compare humidity ranges across labels and ask whether a field trial could support the same conclusion.

### Bug report template

```markdown
## CropSuggest symptom
## Environment and package versions
## Steps and minimal input
## Expected output
## Actual output and relevant error text
## Impact on label prediction or evaluation
```

### Feature request template

```markdown
## User need
## Proposed behaviour and example
## Affected files or data
## How to verify the change
## Trade-offs and alternatives
```

## Community guidelines

Welcome new contributors and explain technical feedback with examples. Credit previous work, discuss evidence respectfully and protect personal information. Contributions across multiple features and projects are welcome.
