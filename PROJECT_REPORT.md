# Campus Pulse: Student Feedback Sentiment Analyzer

**Theme:** NLP-Based Sentiment Analysis  
**Deliverable:** Working educational prototype  
**Group members / course / instructor:** Add your group's details before submission.

## 1. Problem definition

Course coordinators often receive free-text comments about teaching, facilities and student services. Reviewing every comment manually takes time. This project explores whether a supervised NLP classifier can assign an initial sentiment label and summarize predicted sentiment counts for human review.

The intended users are students demonstrating NLP methods and coordinators exploring feedback. The prototype does not determine student grades or staff performance.

## 2. Objectives and scope

1. Classify one English feedback comment as positive, neutral or negative.
2. Process a CSV and visualize sentiment totals.
3. Show model probability estimates and vocabulary contributing to a prediction.
4. Evaluate on held-out data using accuracy, precision, recall, F1 and a confusion matrix.
5. Identify limitations and ethical concerns through additional challenge cases.

The implementation is local, requires no paid API and includes a Streamlit interface. Mixed sentiment, aspect extraction, translation and reliable sarcasm detection are outside the model's supported capabilities.

## 3. Dataset and labels

The primary dataset contains 120 synthetic English comments authored for this prototype. Each class has 30 training and 10 test examples: 90 training and 30 test examples in total. Training and test membership is fixed in the CSV. Examples are not real student responses and contain no personal data.

Positive labels express praise or satisfaction; negative labels express criticism or dissatisfaction; neutral labels describe facts without a clear opinion. Mixed feedback is not inherently neutral. The dataset does not adequately represent mixed comments or variation in actual student language.

Training and test examples share a narrow style and vocabulary. There are no exact normalized duplicates, but semantic overlap still makes the test easier than real deployment. A separate nine-example synthetic challenge set explores known weaknesses. Its class labels are illustrative judgments rather than independently validated annotations. Both sets have now been inspected during model revision, so their scores are reused development diagnostics rather than an untouched benchmark. A new independently labeled external test set is required for a generalization claim.

## 4. System design

```mermaid
flowchart LR
    A[Typed feedback or CSV] --> B[Validate text and size]
    B --> C[TF-IDF plus VADER sentiment features]
    C --> D[Logistic regression]
    D --> E[Label and probability estimates]
    E --> F[Human review and CSV export]
    G[Training examples only] --> C
    H[Fixed test examples] --> I[Evaluation]
    D --> I
```

The software separates model logic (`sentiment.py`) from presentation (`app.py`). Training is cached by dataset content and model version. Submitted comments remain in application memory and are not added to the training set.

TF-IDF converts text into a sparse numerical vector. Frequent terms within a document receive weight, while terms common across training documents receive less weight. Word pairs provide limited context. The vectorizer lowercases text, normalizes accents and uses sublinear term frequency. Stop words are retained to avoid deliberately discarding negation terms, although this does not solve negation understanding.

VADER adds an external English sentiment lexicon and composition rules. Three aggregate scores (compound, positive and negative), scaled by 0.5 to limit their contribution relative to unit-normalized TF-IDF vectors, are appended to the sparse word features. This lets the model use sentiment words absent from the synthetic training vocabulary, such as “delight.” It also introduces lexicon-related failure modes with quoted words and sarcasm. The scaling was revised during development after checking regression and diagnostic outputs; no claim of independent model selection is made.

Logistic regression learns coefficients linking these combined features to the three labels. It uses C=4.0, max_iter=1000 and random_state=42. At inference the class with the largest estimated probability is returned. Inputs with zero known word features and zero lexicon sentiment evidence receive an `unrecognized` status. Empty entries are flagged separately in batch mode.

The interface shows positively contributing features for the predicted class, calculated as feature value times class coefficient, including aggregate lexicon signals. This describes part of the learned score; it is not a causal explanation or a complete account of the decision. Model probabilities are uncalibrated. A value below 60% triggers a review prompt, using a heuristic threshold that has not been validated.

## 5. Implementation

The system uses Python, pandas, scikit-learn, vaderSentiment and Streamlit. The interface includes single-comment analysis, CSV batch analysis, evaluation and project documentation. CSV processing permits up to 1,000 entries with a 2 MB file limit and a 5,000-character limit per entry. Only the text column is retained. Formula-like text is escaped in exports to reduce spreadsheet formula execution risk.

The vectorizer and classifier are contained in one pipeline and fitted on training rows only. Validation rejects duplicate normalized dataset text and invalid labels or splits. No serialized executable model object is loaded from user input.

## 6. Evaluation protocol and results

Run `python evaluate.py` to reproduce exact results in `results/evaluation.json`. The primary measures are accuracy and macro F1, supplemented by per-class precision, recall, F1 and a confusion matrix. A majority-class classifier provides a baseline. Because training labels are balanced, its tied class is selected alphabetically; baseline test accuracy is 33.3%.

The revised model achieved **96.7% accuracy (29/30) and 0.967 macro F1** on the reused synthetic primary set. The confusion matrix, with rows and columns ordered negative / neutral / positive, was:

| Actual / Predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | 9 | 1 | 0 |
| Neutral | 0 | 10 | 0 |
| Positive | 0 | 0 | 10 |

The comment “The professor is dismissive when we ask questions” was incorrectly predicted neutral. The original TF-IDF-only model got 30/30 on this set but failed the user's clearly positive “delight” comment. The revision fixes that reported case without adding it to training data, at the cost of a lower diagnostic score. These results do not establish real-world reliability, statistical robustness or demographic fairness.

The separate challenge outputs are recorded in the same JSON and displayed in the evaluation page. The revised model classified **2 of 9 challenge cases correctly (22.2%)**, compared with 4/9 for the original model. It still misses distant negation, now also misreads the sarcasm example, and mistakes factual mentions of sentiment words for opinions. Spanish and Chinese examples remain unrecognized. This regression is retained and reported rather than hidden: wider sentiment vocabulary does not guarantee better contextual reasoning. An unrecognized prediction counts as incorrect. These deliberately difficult development cases do not estimate production performance.

## 7. Analysis and limitations

The model can associate familiar praise, criticism and factual phrasing with labels. This makes its behavior easy to inspect and its training inexpensive. Word-level associations have clear limits: a negative word mentioned inside a factual statement may influence sentiment incorrectly; a negated positive phrase may retain a positive association; sarcasm can reverse the apparent meaning.

The synthetic corpus is too small and homogeneous to support broad conclusions. It has no multiple-annotator label validation and no measured inter-annotator agreement. Real feedback can contain spelling errors, code switching, slang, long paragraphs and opinions about different aspects. An English model cannot reliably classify other languages. Zero-feature detection catches some unsupported inputs, but familiar word or lexicon evidence can still create confident errors on unrelated text.

The system assigns a single overall class and can hide mixed opinions. Probability estimates are not calibrated, and the review threshold is a presentation aid. There is no validated abstention policy or automatic fairness guarantee.

## 8. Ethics and bias

Student comments can contain sensitive information. Obtain appropriate consent, minimize collection and remove identifying details before using real data. The local prototype avoids external inference services and does not persist submitted feedback, but a deployed version would require defined access controls, retention rules and an explicit privacy review.

Training examples may favor a narrow style of English and misrepresent dialects or students using a second language. No demographic information is included, so demographic error disparities have not been measured. Do not claim the model is unbiased. A future evaluation should audit relevant groups only where consent, privacy and sufficient sample sizes permit, with uncertainty reported.

Use the output to support review. Do not use sentiment labels to rank individual students or teachers, punish criticism or replace reading the actual comments. Summary counts can obscure minority concerns and are predictions rather than verified survey findings.

## 9. Future work

Collect consented, de-identified real feedback. Have two annotators label it independently and adjudicate disagreement. Define a policy for mixed opinions and uncertain examples. Split by respondent, course or duplicate group before fitting models; freeze an external test set. Compare the baseline with this classifier and stronger models on the same held-out data. Assess probability calibration, abstention, subgroup errors and repeated-split variability without repeatedly tuning on the final test set.

## 10. Reproducibility and verification

Setup and launch commands appear in README.md. `python -m pytest -q` checks train/test vocabulary separation, probability normalization, unknown and empty input, duplicate rejection, batch validation, spreadsheet export safety and app navigation and interaction. The evaluation script records Python and scikit-learn versions with measured outputs. Automated checks verify implementation behavior; they do not establish real-world validity.

## References

- [scikit-learn: TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn: LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Streamlit: File uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
- Hutto, C.J. & Gilbert, E.E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text*. ICWSM. [Official implementation](https://github.com/cjhutto/vaderSentiment).
