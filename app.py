"""Run with: python -m streamlit run app.py"""
import pandas as pd
import streamlit as st

from sentiment import (DATA_PATH, LABELS, MODEL_VERSION, analyze_batch, evaluate, export_csv,
                       load_data, predict, read_batch, train_model)

st.set_page_config(page_title="Campus Pulse | Feedback Analyzer", page_icon="◉", layout="wide")


@st.cache_resource
def resources(dataset_bytes, model_version):
    # Bytes are part of the cache key, so editing the dataset retrains the model.
    import io
    data = load_data(io.BytesIO(dataset_bytes))
    model = train_model(data)
    return data, model, evaluate(model, data)


data, model, metrics = resources(DATA_PATH.read_bytes(), MODEL_VERSION)

with st.sidebar:
    st.markdown("## ◉ Campus Pulse")
    st.caption("STUDENT FEEDBACK INTELLIGENCE")
    page = st.radio("Workspace", ["Analyze feedback", "Batch insights", "Model evaluation", "About the project"])
    st.divider()
    st.markdown("**TF-IDF + VADER + Logistic Regression**")
    st.caption("English · 3 sentiment classes · Runs locally")
    st.info("Educational prototype trained on synthetic examples. Review predictions before acting.")
    st.caption("Feedback is processed in memory by this app; it is not written to disk. Downloads are saved by your browser.")

st.caption("CAMPUS PULSE / NLP PROJECT")

if page == "Analyze feedback":
    st.title("Every comment has a story.")
    st.write("Explore the sentiment behind student feedback, one comment at a time.")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Listen to your students")
            st.caption("Write in English. Leave out names, student IDs and other personal details.")
            with st.form("analyze"):
                text = st.text_area("Student feedback", height=180, max_chars=5000,
                                    placeholder="The practical exercises helped me understand the lessons.")
                submitted = st.form_submit_button("Analyze sentiment", type="primary", use_container_width=True)
            st.caption("Try: “The instructor explains clearly.” or “The portal is frustrating to use.”")
    with right:
        with st.container(border=True):
            st.subheader("Sentiment snapshot")
            if submitted:
                try:
                    result = predict(model, text)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    if not result["recognized"]:
                        st.warning("Unrecognized text. No training vocabulary or lexicon sentiment was detected. Try an English course-related comment.")
                    else:
                        icon = {"positive": "↗", "neutral": "→", "negative": "↘"}[result["label"]]
                        st.metric("Predicted sentiment", f"{icon} {result['label'].title()}")
                        st.bar_chart(pd.DataFrame({"Model probability": result["probabilities"]}), color="#0d9488", horizontal=True)
                        if result["confidence"] < 0.6:
                            st.warning("Uncertain prediction: the highest model probability is below 60%. Review the full comment.")
                        st.caption("Probabilities are uncalibrated model estimates; they are not a guarantee of correctness.")
                        if result["signals"]:
                            st.markdown("**Signals supporting this prediction**")
                            st.write(" · ".join(term for term, _ in result["signals"]))
                            st.caption("Word features and VADER lexicon scores with positive contributions to this class score. Lexicon evidence covers sentiment words beyond the small training vocabulary. This is a partial model explanation.")
            else:
                st.write("Your prediction will appear here.")
                st.caption("Three possible sentiments: positive, neutral and negative. Mixed opinions and sarcasm may need human review.")
    st.divider()
    for column, title, description in zip(st.columns(3), ["01 / Read", "02 / Represent", "03 / Classify"],
                                        ["Start with written student feedback.", "Combine TF-IDF features with VADER sentiment evidence.", "Estimate sentiment with a trained classifier."]):
        column.markdown(f"**{title}**")
        column.caption(description)

elif page == "Batch insights":
    st.title("The bigger picture.")
    st.write("Upload a feedback CSV to see sentiment totals and download individual predictions.")
    st.caption("UTF-8 CSV · a column named text · up to 1,000 rows · at most 2 MB and 5,000 characters per entry. Other columns are ignored.")
    st.download_button("Download sample CSV", data=export_csv(pd.DataFrame({"text": [
        "The instructor is helpful and patient.", "The portal is confusing and slow.", "The class meets on Monday."]})), file_name="sample_feedback.csv", mime="text/csv")
    upload = st.file_uploader("Upload student feedback", type=["csv"])
    if upload is not None:
        try:
            frame = read_batch(upload.getvalue())
            results = analyze_batch(model, frame)
        except ValueError as exc:
            st.error(str(exc))
        else:
            counts = results.sentiment.value_counts().reindex(LABELS, fill_value=0)
            for col, label in zip(st.columns(3), LABELS):
                col.metric(label.title(), int(counts[label]))
            st.bar_chart(counts.rename("Feedback count"), color="#0d9488")
            skipped = results.sentiment.isin(["empty", "unrecognized"]).sum()
            if skipped:
                st.warning(f"{skipped} entries are empty or unrecognized. They remain in the results and are excluded from sentiment totals.")
            st.dataframe(results, hide_index=True, use_container_width=True)
            st.caption("Model probability is uncalibrated. Empty and unrecognized entries have no probability. Counts reflect predicted labels, not verified opinions.")
            st.download_button("Download predictions", export_csv(results), "feedback_predictions.csv", "text/csv", type="primary")

elif page == "Model evaluation":
    st.title("Evidence behind the model.")
    st.warning("Reused synthetic development data: these scores do not estimate performance on real student feedback. These examples have been inspected during model revision; a new independent test set is needed.")
    for col, label, value in zip(st.columns(4), ["Test accuracy", "Macro F1", "Majority baseline", "Test examples"],
                                 [f"{metrics['accuracy']:.1%}", f"{metrics['macro_f1']:.3f}", f"{metrics['baseline_accuracy']:.1%}", metrics["test_rows"]]):
        col.metric(label, value)
    st.caption(f"{metrics['train_rows']} training examples · {metrics['test_rows']} fixed test examples · vectorizer fitted only on training text.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Precision, recall & F1")
        report = pd.DataFrame(metrics["report"]).T.loc[LABELS, ["precision", "recall", "f1-score", "support"]]
        st.dataframe(report.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}), use_container_width=True)
    with right:
        st.subheader("Confusion matrix")
        st.caption("Rows = true labels · columns = predicted labels")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=LABELS, columns=LABELS), use_container_width=True)
    st.subheader("Where the model got it wrong")
    if metrics["errors"]:
        st.dataframe(pd.DataFrame(metrics["errors"]), hide_index=True, use_container_width=True)
    else:
        st.info("No errors on this small synthetic test set. This does not establish reliability on real feedback.")
    with st.expander("Inspect the dataset and evaluation method"):
        st.write("The dataset contains 120 authored examples, with 30 training and 10 test examples per class. Test data is never used to fit the vectorizer or classifier. A majority-class baseline always predicts the most frequent training label; ties are broken alphabetically.")
        st.write("Accuracy measures the fraction correct. Precision measures how often a predicted class is correct. Recall measures how many true members of a class are found. F1 combines precision and recall; macro F1 weights the three classes equally.")
        st.dataframe(data, hide_index=True)
    st.subheader("Challenge cases")
    st.caption("Separate synthetic stress cases probe sarcasm, negation, implicit opinions and language limits. They are reused development diagnostics and are not included in the main score.")
    challenge = pd.read_csv(DATA_PATH.parent / "challenge.csv")
    challenge["prediction"] = [predict(model, text)["label"] for text in challenge.text]
    st.dataframe(challenge, hide_index=True, use_container_width=True)

else:
    st.title("From feedback to understanding.")
    st.markdown("""
**Project theme:** NLP-Based Sentiment Analysis  
**Objective:** Help course coordinators explore patterns in written student feedback while keeping a person responsible for interpreting the results.

The system uses a supervised machine learning pipeline. TF-IDF weights words and word pairs, and VADER supplies broader English sentiment evidence using an external lexicon and rules. Logistic regression learns how to combine these features into positive, neutral and negative labels. Neutral means a factual statement without a clear opinion; mixed praise and criticism are not automatically neutral.

**System flow:** Feedback → validation → TF-IDF plus VADER features → logistic regression → predicted label and probabilities → review or CSV export.

**Limitations:** The training set is small, synthetic and English-only. VADER adds external vocabulary but does not solve language understanding. Sarcasm, negation, mixed opinions, unfamiliar subjects and multilingual comments can produce incorrect results. Unrecognized text is flagged only when it contains zero known word or lexicon sentiment features; familiar evidence does not establish that a comment is in scope. The 60% uncertainty threshold is a display heuristic, not a validated reliability boundary.

**Responsible use:** Remove personal details before analysis. Do not use these predictions to grade students, discipline staff or make automated decisions about people. No demographic fairness study has been conducted. Aggregate sentiment can hide minority experiences; read individual comments and investigate errors.

**Next steps:** Collect consented real feedback, use two independent annotators, assess agreement, freeze a separate test set, audit subgroup errors where consent and sample size permit, and compare against stronger models.
""")
    st.download_button("Download project report", (DATA_PATH.parent.parent / "PROJECT_REPORT.md").read_bytes(), "PROJECT_REPORT.md", "text/markdown")
    st.caption("See README.md for setup, reproducibility and a demonstration script.")
