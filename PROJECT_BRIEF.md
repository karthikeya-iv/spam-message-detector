# Spam Message Detector — Project Brief

## Purpose

Build a small app that helps a person judge whether a text message may be spam. The app will show a prediction and confidence so the person can decide what to do.

## Scope for the first version

- **Input:** One text message pasted or typed by the user.
- **Output:** A `Spam` or `Not spam` prediction, a confidence score, and a note when the model is uncertain.
- **User action:** The user reviews the result and makes their own decision.
- **Initial model:** A text-classification pipeline using TF-IDF features and Logistic Regression.
- **Initial interface:** A simple local web page for entering a message and viewing the result.

## Out of scope

The first version will not automatically delete, block, forward, or report messages. It will not connect to a user's SMS inbox or store message text by default.

## Success goal

On a held-out test set that was not used to train or tune the model:

- Reach at least **90% recall for spam** (catch at least 9 out of 10 spam messages).
- Keep **precision for the “Not spam” class at 98% or higher**, to reduce legitimate messages incorrectly marked as spam.
- Report precision, recall, F1 score, and a confusion matrix; do not use accuracy alone.

These are initial evaluation targets, not guaranteed model performance. If the available dataset cannot meet both targets, document the tradeoff and prioritize avoiding false alarms on legitimate messages.

## Data and privacy principles

- Use a labeled dataset whose license permits the intended use, and record its source.
- Keep personal or private messages out of the public project unless the owner has explicitly allowed their use.
- Do not retain user-entered message text by default.
- Treat the model's result as a suggestion; it can be wrong.

## First milestone

Prepare a licensed labeled dataset, train the baseline classifier, and evaluate it on a held-out test set. Build the interface after the baseline's performance and limitations are understood.
