# Campus Pulse — Student Feedback Sentiment Analyzer

A local NLP course project that classifies English student feedback as positive, neutral or negative using TF-IDF, VADER sentiment features and logistic regression. VADER supplies sentiment vocabulary beyond the small training corpus; the classifier learns how to combine both feature sources.

## Start on Windows

Double-click `start.bat` to launch using the local project environment. It installs dependencies on first use if needed. Alternatively, from this folder in PowerShell (Python 3.11 recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. No API key or paid service is required. The app trains the small model locally on startup and caches it in memory. Stop the server with Ctrl+C. If using an environment with the requirements already installed, run `python -m streamlit run app.py`.

For a recording, follow [RECORDING_GUIDE.md](RECORDING_GUIDE.md) and upload the ready-made [demo CSV](data/demo_feedback.csv).

## Features

- Single-feedback sentiment, estimated probabilities and supporting vocabulary.
- CSV upload, sentiment totals and downloadable predictions.
- Input limits and explicit handling of empty and unrecognized text.
- Accuracy, per-class precision/recall/F1, macro F1, confusion matrix and error examples.
- Separate challenge cases that expose limitations.
- Project report available in the app and in `PROJECT_REPORT.md`.

## Reproduce the analysis

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m pytest -q
```

Measured results, versions and challenge outputs are written to `results/evaluation.json`. The fixed dataset has 90 training and 30 test examples. Features are fitted only on training text; test rows are never used for training. Model settings are fixed, with no parameter search. The model is not persisted as an unsafe pickle.

**All bundled examples are synthetic.** The current model gets 29/30 primary examples and 2/9 stress cases correct. These datasets have been inspected during development and are now reused diagnostics, not an untouched benchmark. The broader lexicon fixes unseen praise such as “a delight,” but does not solve sarcasm or quoted sentiment. See `data/README.md` for provenance, label definitions and a plan for collecting real data.

The VADER lexicon is supplied by the installed package and does not require a network request at inference. Its three aggregate scores (compound, positive and negative), scaled by 0.5, are combined with TF-IDF vectors. Regression tests include the user-reported “delight” sentence and other praise, criticism and simple negation examples. They are development tests rather than independent accuracy evidence.

## CSV format

```csv
text
The teacher gives helpful examples.
The portal is frustrating to use.
The class meets on Tuesday.
```

Include a `text` header. Quote text containing commas according to CSV conventions. Other columns are ignored. Maximum: 1,000 rows, 2 MB and 5,000 characters per entry. Empty and unrecognized rows stay in the output but do not enter the three sentiment totals. The downloadable sample is also available on the Batch insights page. Exported spreadsheet formula prefixes are escaped with a leading apostrophe.

## Five-minute demonstration

1. Explain the problem: manually reading many student comments takes time.
2. Analyze “The teacher is helpful and excellent.” Show the label, probability estimates and supporting terms.
3. Analyze “The portal is frustrating to use.” Explain that predictions come from a learned classifier.
4. Upload the sample CSV and download its predictions.
5. Open Model evaluation. Explain the train/test separation, baseline, F1 and confusion matrix.
6. Show challenge failures and discuss why synthetic results are insufficient for deployment.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `sentiment.py` | Data validation, training, prediction, batch processing and evaluation |
| `evaluate.py` | Reproducible evaluation command |
| `data/feedback.csv` | Fixed synthetic train/test data |
| `data/challenge.csv` | Additional synthetic stress cases |
| `PROJECT_REPORT.md` | Design, analysis, limitations and ethics |
| `tests/` | Pipeline, validation, export and app interaction checks |

## Privacy and use

The server binds to the local machine. The application does not write submitted feedback or uploads to disk or call a remote inference service. Browser downloads create local files. Streamlit usage telemetry is disabled. Remove names and identifiers before analysis. This is a demonstration for human review, not a system for grading or making decisions about individuals.

## Technical references

- [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
- [VADER lexicon and rules](https://github.com/cjhutto/vaderSentiment): Hutto, C.J. & Gilbert, E.E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text*. ICWSM.
