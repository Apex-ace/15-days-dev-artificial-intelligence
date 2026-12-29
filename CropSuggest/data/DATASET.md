# Crop Recommendation Dataset

[Local CSV](raw/dataset.csv) · [Project guide](../README.md)

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) · Atharva Ingle, Kaggle · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) with a copy in `data/Apache-2.0.txt`.

The publisher augmented Indian rainfall, climate and fertilizer datasets. Each row associates conditions with a crop. Crop_recommendation.csv is included byte for byte under a local filename. No site identifiers, collection dates or yield outcomes are supplied.

| Property | Value |
|---|---|
| Records | 2,200 |
| Columns | 8 including target |
| Baseline inputs | 7 source fields |
| Predictors | `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` |
| Target | `label` |
| Labels | apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon |

| Field | Type | Meaning and units |
|---|---|---|
| N | integer | Nitrogen content ratio, scale unspecified |
| P | integer | Phosphorus content ratio, scale unspecified |
| K | integer | Potassium content ratio, scale unspecified |
| temperature | decimal | Temperature in degrees Celsius |
| humidity | decimal | Relative humidity in percent |
| ph | decimal | Soil pH, dimensionless |
| rainfall | decimal | Rainfall in mm, period unspecified |
| label | text | Associated crop name, target |


## Coverage and quality

No blank cells. The 22 labels each have 100 examples. The records are augmented and balanced by crop. A random row split does not test new farms or seasons. No evidence of yield, profitability or local crop suitability follows from predicting a label.

## Exploration

Compare humidity ranges across labels and ask whether a field trial could support the same conclusion.

## Preprocessing ideas

Check measurement scales and provenance before combining new field records. Preserve the source file. Keep derived tables under `data/processed/` and document their units and transformations.

## Attribution

Credit Atharva Ingle, Kaggle for [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). The transformations for this copy are described above. Retain source and licence information with redistributed copies. Educational prediction only. Consult a local agricultural expert before farming decisions.
