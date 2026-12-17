# Model card: SMS Spam Detector

## Summary

This project uses a scikit-learn text-classification pipeline with word and character TF-IDF features and Logistic Regression. A validation-selected threshold converts the model's spam score into `spam` or `not_spam`.

## Intended use

Educational demonstration and optional human review of English SMS-like messages. The output is a suggestion, not a definitive judgment. A person should review the message before acting.

## Not intended for

- Automatically deleting, blocking, forwarding, or reporting messages.
- High-stakes decisions or use as the only spam/security control.
- General email, social media, other languages, or current mobile spam without additional representative evaluation.

## Data and attribution

The model was trained and evaluated with the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), attributed to Almeida and Hidalgo (2011), DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84). UCI lists the dataset as CC BY 4.0. The dataset has 5,574 messages; after whitespace normalization and removing duplicate message text, 5,160 remained. The project split these into 4,128 training rows and 1,032 held-out test rows, stratified by class with seed 42.

## Evaluation

Model choice and threshold were selected on a validation subset of the training data, with a minimum validation spam precision of 95%. The selected validation result was 96.15% spam precision and 97.09% spam recall at threshold `0.182795`.

On the held-out test split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Not spam | 99.55% | 98.78% | 99.17% | 904 |
| Spam | 91.85% | 96.88% | 94.30% | 128 |

Confusion matrix (actual rows; predicted columns ordered `not_spam`, `spam`): `[[893, 11], [4, 124]]`.

## Limitations and risks

- This is a small, older corpus and may not represent modern scams, changing spam tactics, other regions, or other languages.
- Test spam precision (91.85%) was lower than the validation precision target; 11 legitimate messages were flagged in the test set.
- Model scores are not guaranteed to be calibrated probabilities.
- A false positive could cause a legitimate message to be overlooked; a false negative could let spam pass.
- Further model choices should use new validation data or cross-validation on training data. Keep the held-out test set out of tuning.

## Privacy

The app runs locally. It does not save the entered message text. If the user submits feedback, only timestamp, predicted label, corrected label, model score, and threshold are recorded in the local, Git-ignored `data/feedback.csv`. Feedback is not used for automatic retraining.

## Reproduction

Follow the setup, preparation, training, evaluation, and app instructions in [README.md](README.md). The dataset and trained model are local files and are intentionally excluded from Git.
