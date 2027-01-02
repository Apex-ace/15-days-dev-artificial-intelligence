# RoadVision — traffic sign classification

Offline classification of one tightly cropped sign into 12 supported GTSRB classes. This is not an object detector, camera safety system or driving aid.

## Run (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py metrics
python main.py predict --image path/to/cropped-sign.png
python main.py batch --folder path/to/cropped-signs --output predictions.json
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Linux/macOS: `source .venv/bin/activate`. The trained model is included and prediction works without TensorFlow or benchmark images. Only load trusted joblib artifacts.

## Training or re-evaluation

```powershell
python -m pip install opencv-python-headless==4.11.0.86
python prepare_data.py
python train.py
python main.py evaluate
```

Preparation obtains the original official GTSRB archives if absent, or uses local originals stored in data/raw. Image cache is not included due to uncertain redistribution terms. The prepared cache keeps image IDs and groups and embeds no label information into image features. OpenCV area interpolation reproduces the prior official cache; if unavailable, a portable NumPy area average is used (minor pixel rounding differences may occur). Both training and inference normalize RGB bytes to [0,1]. The included test benchmark used the local earlier RoadVision GTSRB cache, not decorative assets.

The original supplied CNN model is preserved as models/sign.keras, and its trained convolution and dense weights have been extracted to models/cnn_weights.npz. They are evaluated with the same architecture in NumPy (two valid convolutions, ReLU, 2×2 max pooling, dense feature layer and softmax). The one-time extraction used the HDF5 system library; optional extract_weights.py reproduces the conversion with h5py installed.

## Model redesign

- Frozen 64-dimensional learned CNN embeddings from the supplied pretrained model.
- Deterministic HOG-like gradient features (324) and spatial pooled RGB features (192); 580 combined features.
- Newly fitted class-balanced logistic heads on embeddings, with and without shape/color features.
- Compare original CNN and different head/CNN ensemble weights using validation macro-F1; test evaluation is separate.
- Selected hybrid: CNN + HOG/RGB balanced logistic head, equal 50:50 mixture with original CNN softmax.
- Fixed review heuristics: top score below .80, top-two margin below .15, or low spatial contrast below .025. These are not calibrated uncertainty or validated unknown-sign detection.

## Performance

| Metric | Supplied CNN (NumPy port) | Selected redesigned model |
|---|---:|---:|
| Validation accuracy | 97.08% | 97.88% |
| Validation macro-F1 | 0.9635 | 0.9780 |
| Official test accuracy | 95.01% | 95.78% |
| Official test macro-F1 | 0.8950 | 0.9066 |
| Official test top-3 accuracy | 98.65% | 99.27% |

The official partition contains 5,610 frames across 12 supported classes. Training: 13,740 frames, 458 tracks; validation: 3,390 frames, 113 tracks. Original track split was reused and validated. The supplied CNN was previously trained; no claim is made that its pretrained parameters are new or that the official benchmark was never inspected in previous work. Review flags are heuristics; unknown signs can still be confidently misclassified. The classifier misses some signs and is not safe for driving.

## Code structure

- src/config.py — class mapping, paths, thresholds and settings.
- src/data_loader.py — cache validation and track grouping.
- src/preprocessing.py — RGB decoding, resize and normalization.
- src/cnn_model.py — pretrained CNN NumPy inference and weights.
- src/features.py — deterministic shape/color descriptors and CNN embeddings.
- train.py — head training, validation selection and benchmark evaluation.
- src/prediction.py — shared scores, ranking, review flags and batch prediction.
- src/artifacts.py — model persistence and version validation.
- src/evaluation.py — metrics and review diagnostics.
- main.py, app.py, notebooks/RoadVision.ipynb — same saved model.

Streamlit was syntax-checked, but not launched in this environment. The CLI, notebook and automated tests were executed. See data/README.md for GTSRB source attribution and preparation details.
