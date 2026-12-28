# Contributing to PricePredict

Welcome to the **house price prediction** project. How much can the size and layout of a home tell us about its recorded price? Enter five property measurements to see a numerical estimate and the typical size of an error on held-out houses. We welcome code, analysis, design, documentation and testing across topics and projects. **Your pull request is your submission.**

[Project guide](README.md) · [Dataset notes](data/DATASET.md) · [Notebook](notebooks/PricePredict.ipynb)

## Development environment

Fork the [domain repository](https://github.com/jitacm/15-days-dev-artificial-intelligence) with GitHub's Fork button. Replace YOUR-USERNAME with your account name.

```bash
git clone https://github.com/YOUR-USERNAME/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence/PricePredict
git remote add upstream https://github.com/jitacm/15-days-dev-artificial-intelligence.git
git switch -c feature/pricepredict-location-encoding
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

Start with `python main.py` and the [worked example](README.md#example-input-and-output). Open `python -m notebook notebooks/PricePredict.ipynb` to see area versus price.

| Change | Start here | Keep in mind |
|---|---|---|
| Data | `src/load_data.py` | Five property counts and measurements feed the model. |
| Training | `src/train.py` | Linear regression uses 436 training records. |
| Prediction | `src/predict.py` | Keep input order consistent between the notebook and terminal. |
| User interaction | `main.py` | Type five values in prompt order. Use the same units as the source table. |

## Contribution opportunities

These are proposed changes. The paths are suggestions, including new test files. Each acceptance check describes an observable outcome to include in review.

### Beginner

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Data preprocessing | **Amenity audit** — List nonstandard yes/no values by housing column. | `src/load_data.py` | A stray maybe is flagged with the correct column. |
| Exploratory data analysis | **Parking profile** — Report house counts by number of spaces. | `notebooks/PricePredict.ipynb` | Counts sum to the property total. |
| Data visualization | **Area histogram** — Show the spread of floor areas in labelled bins. | `notebooks/PricePredict.ipynb` | Every area contributes to a bin and units stay unspecified. |
| User interface | **Room count prompts** — Reject fractional and negative bedroom counts. | `main.py` | A fractional entry prompts again without losing area. |
| Testing | **Property order tests** — Check how inputs map to named columns. | `tests/test_pricepredict.py` | Swapping baths and stories fails the test. |
| Documentation | **Housing glossary** — Explain parking and preferred area fields using a listing. | `README.md` | The guide distinguishes a flag from a street address. |
| Code quality | **Prompt definitions** — Keep input text beside the property field it describes. | `main.py` | Reordering two prompts preserves prediction meaning. |
| Exploratory data analysis | **Sale price quartiles** — Summarise prices within bedroom groups. | `notebooks/PricePredict.ipynb` | A hand-checked group matches the printed median. |

### Intermediate

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Data preprocessing | **Missing measurements** — Fit median replacement for numeric housing fields. | `src/train.py` | Changing a held-out area leaves the learned median unchanged. |
| Data preprocessing | **Duplicate listings** — Flag identical property descriptions for review. | `src/load_data.py` | Two records sharing only area remain separate. |
| Data preprocessing | **Outlier review** — Mark extreme price and area values without dropping them. | `src/load_data.py` | The report records thresholds and affected row indices. |
| Feature engineering | **Preferred area feature** — Include the yes/no area preference without assuming coordinates. | `src/train.py` | A listing with a missing flag still has a defined transformation. |
| Feature engineering | **Furnishing categories** — Encode furnishing status on the training partition. | `src/train.py` | An unseen furnishing value preserves the input width. |
| Feature engineering | **Room density** — Derive rooms per area from bedroom and bathroom counts. | `src/train.py` | A zero area produces a clear validation error. |
| Data visualization | **Estimate comparison** — Plot recorded against estimated prices with an equality line. | `notebooks/PricePredict.ipynb` | The plot has one marker per held-out house. |
| Data visualization | **Housing heatmap** — Compare numeric relationships using training records. | `notebooks/PricePredict.ipynb` | Row and column labels match and diagonals equal one. |
| Machine learning | **Root mean square error** — Report RMSE beside MAE in price units. | `src/train.py` | Errors of zero and four yield RMSE near 2.828. |
| Machine learning | **Explained variance measure** — Report the R squared regression score with interpretation. | `src/train.py` | A perfect fixture gives 1 and poor fits may be negative. |
| User interface | **Listing batch entry** — Read named housing columns from a local CSV. | `main.py` | Results preserve input order and identify invalid rows. |
| User interface | **Estimate export** — Write estimates and property fields to a requested CSV. | `main.py` | A round trip preserves prices and leaves raw data unchanged. |
| Performance | **Batch timing** — Measure single-row versus vectorised housing prediction. | `src/train.py` | Both paths agree on all rows before timing is reported. |

### Advanced

| Area | Proposal and expected functionality | Suggested files | Acceptance criteria |
|---|---|---|---|
| Machine learning | **Tree regression** — Compare a depth-limited tree to the linear fit. | `src/train.py` | Both report MAE for identical test indices. |
| Machine learning | **Forest baseline** — Evaluate a seeded forest of regression trees. | `src/train.py` | A repeated run reproduces the reported error. |
| Machine learning | **Housing validation folds** — Assess MAE variation on training folds. | `src/train.py` | Report mean and spread without using final test rows. |
| Code quality | **Model reuse** — Save a trusted local fitted estimator with its field order. | `src/train.py` | Reloaded predictions agree and incompatible schema is rejected. |

## Coding and documentation standards

- Follow [PEP 8](https://peps.python.org/pep-0008/). Use four spaces, descriptive snake_case names and short functions. Document measurement units, shapes and return types where they matter.
- Separate file reading, estimator fitting and user interaction. Keep code paths relative to the project. Use CPU-friendly Python tools and document new dependencies.
- Explain the reason for a transformation. Update the example when a prompt or output changes. Use relative Markdown links, descriptive plot labels and text alternatives for visuals.
- Keep experiments reproducible from a fresh notebook kernel. Remove stale outputs, private paths and scratch cells before review.

## Dataset handling and machine learning

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) · M Yasser H, Kaggle · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Preserve the original CSV. Document attribution, permission, schema changes and transformations for additional data. Use `data/processed/` for derived files. Never commit sensitive examples or local environments.

Exclude price from all predictors, including any future derived columns. Split before fitting preprocessing. Use seed 42 for the baseline and record any other seeds. Select parameters on training folds, then evaluate on untouched rows. Compare against **Mean absolute error: 1,127,483.35** on the same 109 test rows. Explain differences in data, metric and runtime even when performance falls. A model estimate in source units, not a property valuation.

## Testing requirements

1. Run `python main.py` with the [example input](README.md#example-input-and-output). Record the interpreter and library versions.
2. Enter text for the area. The process should stop with a conversion message.
3. Exercise the acceptance criteria for your changes, including boundary cases. For new standard-library tests run `python -m unittest discover -s tests` once your tests directory exists.
4. Run all notebook cells from a fresh kernel. Confirm that the estimate or label and metric follow the same logic as the terminal.
5. Run `git diff --check` and inspect `git status --short`. Exclude generated model files, caches and environment paths.

## Commits and pull requests

Stage relevant paths with `git add`, inspect `git diff --cached` and use descriptive messages. Examples include `feat(pricepredict): add location encoding` and `docs(pricepredict): explain mean absolute error`.

Push with `git push -u origin HEAD`. Open a pull request from your fork to the upstream default branch. Mention PricePredict in the title and link related issues. Explain the behaviour before and after the change. Respond to review comments with commits on the same branch.

### Pull request template

```markdown
## PricePredict changes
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

Search [existing issues](https://github.com/jitacm/15-days-dev-artificial-intelligence/issues) for related work and add context where useful. Include the project name in the title. Use public, reproducible examples. Inspect the area range and compare parking counts before deciding whether a large home is exceptional.

### Bug report template

```markdown
## PricePredict symptom
## Environment and package versions
## Steps and minimal input
## Expected output
## Actual output and relevant error text
## Impact on price prediction or evaluation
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
