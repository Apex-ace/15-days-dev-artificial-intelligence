# Housing Prices Dataset

[Local CSV](raw/dataset.csv) · [Project guide](../README.md)

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) · M Yasser H, Kaggle · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The file has no age, exact location or property ID. Each row describes a residential property with a recorded price. The included file is the unchanged Housing.csv under a local filename. The publisher does not establish currency, area units, valuation date or geographic scope.

| Property | Value |
|---|---|
| Records | 545 |
| Columns | 13 including target |
| Baseline inputs | 5 source fields |
| Predictors | `area`, `bedrooms`, `bathrooms`, `stories`, `parking` |
| Target | `price` |
| Labels | Continuous price. No discrete target categories. |

| Field | Type | Meaning and units |
|---|---|---|
| price | integer | Recorded price in source units, target |
| area | integer | Property area in source units |
| bedrooms | integer | Bedroom count |
| bathrooms | integer | Bathroom count |
| stories | integer | Number of storeys |
| mainroad | text | Main road access, yes/no |
| guestroom | text | Guest room, yes/no |
| basement | text | Basement, yes/no |
| hotwaterheating | text | Hot water heating, yes/no |
| airconditioning | text | Air conditioning, yes/no |
| parking | integer | Parking spaces |
| prefarea | text | Preferred area flag, yes/no |
| furnishingstatus | text | furnished, semi-furnished or unfurnished |


## Coverage and quality

No blank cells. Several amenities are categorical and do not enter the baseline. A high price may reflect location or amenities omitted from the five inputs. The model can extrapolate to implausible values and cannot establish the market price of a particular home.

## Exploration

Inspect the area range and compare parking counts before deciding whether a large home is exceptional.

## Preprocessing ideas

Check units and investigate unusual area values before encoding amenities. Preserve the source file. Keep derived tables under `data/processed/` and document their units and transformations.

## Attribution

Credit M Yasser H, Kaggle for [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset). The transformations for this copy are described above. Retain source and licence information with redistributed copies. A model estimate in source units, not a property valuation.
