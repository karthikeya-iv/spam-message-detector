# Spam Message Detector

A local-first spam text classifier project. The first milestone is a clean Python setup; later stages will add data preparation, model training, evaluation, and the user interface.

## Project layout

```text
spam-message-detector/
├── data/                 # Local labeled data (not committed)
├── models/               # Trained model files (not committed)
├── src/                  # Python source code
│   └── __init__.py
├── .gitignore
├── PROJECT_BRIEF.md
├── README.md
└── requirements.txt
```

## Set up Python

Use Python 3.10 or newer. From this folder, create and activate a virtual environment:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the exact package versions used to train the included model, install `requirements-lock.txt` instead of `requirements.txt`.

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project is ready for the next stage when the packages install successfully. No dataset or trained model is included yet.

## Prepare the dataset

After placing the extracted UCI `SMSSpamCollection` file in `data/`, run:

```powershell
python -m src.prepare_data
```

This validates the labels, drops blank rows and exact duplicate message text, maps `ham` to `not_spam`, and creates a reproducible stratified 80/20 split in `data/train.csv` and `data/test.csv` (random seed 42). The source file remains unchanged. Both output files are ignored by Git. Use `python -m src.prepare_data --help` to see options.

## Train the baseline model

After preparing the data, run:

```powershell
python -m src.train_model
```

The script fits a TF-IDF + Logistic Regression pipeline using only `data/train.csv` and saves it to `models/spam_classifier.joblib`. The test split is kept aside for the evaluation stage. Use `python -m src.train_model --help` to see options.

## Evaluate once on the held-out split

After training, run:

```powershell
python -m src.evaluate_model
```

This reports precision, recall, F1, and the confusion matrix using `data/test.csv`. Keep this test split out of model tuning; use validation or cross-validation on the training portion for later model changes.

### Baseline result (first held-out evaluation)

Using the UCI dataset, 414 duplicate messages were removed after whitespace normalization, leaving 5,160 messages. The fixed 80/20 stratified split contains 4,128 training messages and 1,032 test messages. The baseline achieved:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Not spam | 95.46% | 100.00% | 97.68% |
| Spam | 100.00% | 66.41% | 79.81% |

The confusion matrix (actual rows; predicted columns in order `not_spam`, `spam`) is `[[904, 0], [43, 85]]`. It caught 85 of 128 spam messages and missed 43. The initial 90% spam-recall target was not met. Treat this as the baseline; improve with validation data or cross-validation on the training split, and keep the held-out test set for a final check.

## Data and model files

Put a properly licensed labeled dataset in `data/` when completing the data-preparation stage. Local CSV data and model artifacts are ignored by Git so they are not accidentally published. Record the dataset source and license in the project documentation before using or sharing it.

See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for the scope, success goals, and privacy principles.

For intended use, evaluation details, privacy behavior, dataset attribution, and limitations, see [MODEL_CARD.md](MODEL_CARD.md).

## Model comparison and improved detector

Run `python -m src.compare_models` to compare word TF-IDF, class-weighted word TF-IDF, character n-grams, and combined word+character features on an inner validation split from `train.csv`. It selects the highest validation spam recall among candidates meeting at least 95% validation spam precision, then refits the selected pipeline on all training rows. It does not read the held-out test file.

The combined word+character model achieved 96.15% validation spam precision and 97.09% validation spam recall at threshold `0.182795`. Its held-out test results were 91.85% spam precision, 96.88% spam recall, and 94.30% spam F1. It caught 124 of 128 spam messages and missed 4; 11 legitimate messages were incorrectly flagged. Confusion matrix (actual rows; predicted columns ordered `not_spam`, `spam`): `[[893, 11], [4, 124]]`. This exceeds the 90% spam-recall goal, although test spam precision fell below the 95% validation constraint. The corpus is small and older, so the tradeoff should be checked on newer, representative messages before real-world use.

## Run the local app

Activate the virtual environment and start Streamlit from the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Paste a message and select **Check message**. The app uses the saved threshold and displays the model's spam score. Messages whose score is close to the cutoff get a review warning. Entered text is not written to a file or database by the app.

## Feedback handling

After a prediction, a learner can optionally save whether it was correct or provide the corrected label. The app stores only the UTC timestamp, predicted label, corrected label, spam score, and threshold in `data/feedback.csv`; it never stores the message text. Feedback is not used to retrain the model automatically. Review and clean feedback before considering it for a future training run.

## Tune spam recall using training data only

Run:

```powershell
python -m src.tune_threshold
```

This makes a stratified 80/20 fit/validation split from `data/train.csv`, chooses the threshold with the highest validation spam recall while requiring at least 95% spam precision, then refits the model on all training rows. It saves the model and locked threshold together. It does not read `data/test.csv`. After selecting the threshold, run `python -m src.evaluate_model` for the held-out test evaluation.

### Tuned threshold and final held-out result

The validation split selected threshold `0.323672`, reaching 97.83% spam precision and 87.38% spam recall on validation. The model was then refit on all 4,128 training rows. With that threshold locked, its final held-out test results were:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Not spam | 97.40% | 99.45% | 98.41% |
| Spam | 95.41% | 81.25% | 87.76% |

Confusion matrix, with actual rows and predicted columns ordered `not_spam`, `spam`: `[[899, 5], [24, 104]]`. Recall improved from 66.41% to 81.25%, catching 19 more spam messages than the baseline, while spam precision remained above the 95% validation constraint on this test set. The 90% spam-recall target is still not met; further gains may require a stronger model or broader data, and should be tuned on training-only validation rather than this test set.
