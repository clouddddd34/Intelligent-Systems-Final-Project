# Dataset provenance

`feedback.csv` contains 120 synthetic English examples authored for this educational prototype: 90 training rows and 30 fixed test rows, balanced across three labels. These are invented examples, not collected student responses. No personal data is included.

The `split` column fixes training and test membership. Test examples were separately written but share the vocabulary and style of the training data. No parameter search is performed against them. This small, easy test set is not an independent real-world benchmark. Scores must not be represented as performance on university feedback.

Label guide:

- **positive**: mainly praise or satisfaction.
- **negative**: mainly criticism or dissatisfaction.
- **neutral**: factual statements without a clear evaluative stance. Mixed opinions are not automatically neutral.

`challenge.csv` adds nine synthetic stress cases, kept separate from the training set and primary test set. They probe sarcasm, negation, implicit sentiment, multilingual text and mentions of sentiment words. These illustrative cases are not sampled to represent real-world frequency, and no parameters are tuned against them. An `unrecognized` outcome counts as incorrect in the challenge accuracy.

For a stronger study, collect consented, de-identified feedback; ask two annotators to label it independently; adjudicate disagreements; measure inter-annotator agreement; and freeze an external test set before changing the model. Split by respondent/course or near-duplicate group before training to avoid leakage. Add mixed, sarcastic, multilingual and out-of-domain examples to an explicitly separate challenge set.

Revision note: after the first prototype, the primary and challenge outputs were inspected while adding VADER lexicon features to address unfamiliar praise. They are now reused development diagnostics. Earlier statements about fixed membership and no fitting on test rows still apply, but neither set is an untouched model-selection benchmark. The user-reported sentence is checked in regression tests and has not been added to training data. VADER's external lexicon is distributed by its package; see the project report for attribution.
