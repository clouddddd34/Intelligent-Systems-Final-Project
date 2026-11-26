# Recording the Campus Pulse demonstration

Allow about 3–4 minutes. Open http://localhost:8501 after running `start.bat`. Increase browser zoom if the text is hard to read in your recording. Close unrelated tabs and hide notifications before recording.

## 1. Introduce the project (20 seconds)

Say: “Campus Pulse is a student feedback sentiment analyzer. It combines TF-IDF and VADER sentiment features with logistic regression to predict positive, neutral or negative sentiment. This is an educational prototype trained on synthetic examples.”

## 2. Show individual predictions (60 seconds)

On **Analyze feedback**, enter each sentence and click **Analyze sentiment**:

| Comment | Expected prediction |
| --- | --- |
| The teacher is helpful and excellent. | Positive |
| The portal is frustrating to use. | Negative |
| The class meets on Monday. | Neutral |
| The teacher was a delight when he was explaining the modules. | Positive |

Point to the changing predicted label, probability chart and supporting terms. Say: “The classifier learned associations from labeled training examples. The probabilities are model estimates, not guarantees.”

## 3. Show batch processing (40 seconds)

Open **Batch insights**. Upload `data/demo_feedback.csv` from the project folder. Show the three rows and sentiment totals, then click **Download predictions**. Open the downloaded file if useful for your recording. This demonstrates that the system processes a file and exports its results.

## 4. Show measured evaluation (40 seconds)

Open **Model evaluation**. Point out the 90 training examples, 30 diagnostic examples, majority baseline, per-class metrics and confusion matrix. Say: “The vectorizer and classifier are fitted only on training data. The revised model gets 29 out of 30 on this small synthetic diagnostic set, compared with a 33.3 percent majority baseline. We have inspected these examples during development, so a new independent test set is needed to estimate real-world accuracy.”

## 5. Demonstrate a limitation honestly (30 seconds)

Scroll to **Challenge cases**. Show that `I do not think this course is helpful` is incorrectly classified as positive. You can also type it into the single-feedback page. Explain: “The model can miss negation and context. The revised model gets only 2 out of 9 separate challenge cases correct, down from 4 out of 9 for the original. Adding a broader lexicon fixes unfamiliar praise but can worsen sarcasm and quoted-word errors. Real deployment requires more varied, independently labeled student feedback and human review.”

## 6. Close with the design (20 seconds)

Open **About the project** and briefly explain the flow: input validation → TF-IDF plus VADER features → logistic regression → sentiment output. Mention privacy, English-only training and the need for human interpretation.

## Optional implementation evidence

In a terminal opened in the project folder, run these commands if your instructor wants verification beyond the interface:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate.py
```

The tests check implementation behavior, including avoiding test-vocabulary leakage and validating uploads. The evaluation script writes measured results to `results/evaluation.json`. Neither substitutes for a real-world validation study.
