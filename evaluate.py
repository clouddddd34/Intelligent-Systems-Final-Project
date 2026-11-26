"""Write measured results without fabricating or hand-editing scores."""
import json
import platform
from pathlib import Path

import sklearn
import pandas as pd
from sentiment import MODEL_VERSION, evaluate, load_data, train_model, predict


def main():
    data = load_data()
    model = train_model(data)
    result = evaluate(model, data)
    result["model_version"] = MODEL_VERSION
    result["evaluation_status"] = "Reused synthetic development diagnostics after model revision; not an untouched external test set."
    result["external_features"] = {"source": "VADER English sentiment lexicon and rules", "version": "3.3.2", "scale": 0.5}
    challenge = pd.read_csv(Path(__file__).parent / "data" / "challenge.csv")
    challenge["prediction"] = [predict(model, text)["label"] for text in challenge.text]
    result["challenge"] = {
        "description": "9 synthetic stress cases; unrecognized predictions count as incorrect. Not representative of real-world frequency.",
        "accuracy": float((challenge.label == challenge.prediction).mean()),
        "rows": challenge.to_dict("records"),
    }
    result["dataset"] = "120 synthetic authored examples; not real student feedback"
    result["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__}
    target = Path(__file__).parent / "results"
    target.mkdir(exist_ok=True)
    (target / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Accuracy: {result['accuracy']:.3f} | Macro F1: {result['macro_f1']:.3f} | Baseline: {result['baseline_accuracy']:.3f}")
    print(f"Saved {target / 'evaluation.json'}")


if __name__ == "__main__":
    main()
