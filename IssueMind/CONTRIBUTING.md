# Contributing

Use shared feature definitions and configuration. Keep duplicate groups entirely in their repository partition; never use group IDs or target labels as model features. Fit encoders and classifiers only on training repositories. Select thresholds on validation only. Run python main.py train and python -m unittest discover -s tests -v after changing the model. Review all flagged candidates manually.
