# Data guide

[AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Raw CSV is unchanged (10,000 rows, 14 columns, 339 labeled failures).

UDI and Product ID are identifiers. Type (L/M/H) and five measurements (air and process temperature in K, speed in rpm, torque in Nm, wear in min) are model inputs. Machine failure is the supervised target. TWF, HDF, PWF, OSF and RNF are evaluation-only failure-mode labels. Derived features are temperature difference, mechanical power and wear torque. Preserve ordering: 60% train, 20% validation, 20% held-out test. See root README for exact contract, limitations and run commands.
