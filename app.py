"""Local Streamlit interface for the Spam Message Detector."""

import csv
from datetime import datetime, timezone
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
LOW_MARGIN = 0.10
FEEDBACK_PATH = ROOT / "data" / "feedback.csv"

st.set_page_config(page_title="Spam Message Detector", page_icon="🛡️", layout="centered")
st.title("Spam Message Detector")
st.write("Paste a text message to get a model-based spam estimate. Review the result before deciding what to do.")


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


if not MODEL_PATH.exists():
    st.warning("The trained model is not available yet. From the project folder, run `python -m src.compare_models`.")
    st.stop()

try:
    saved = load_bundle(str(MODEL_PATH))
    model = saved["model"] if isinstance(saved, dict) else saved
    threshold = float(saved.get("threshold", 0.5)) if isinstance(saved, dict) else 0.5
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

message = st.text_area("Message text", height=160, placeholder="Paste a message here…", max_chars=10_000)
if st.button("Check message", type="primary", use_container_width=True):
    text = message.strip()
    if not text:
        st.info("Enter a message first.")
    else:
        classes = list(model.classes_)
        if "spam" not in classes or "not_spam" not in classes:
            st.error("The loaded model does not have the expected spam/not_spam classes.")
        else:
            spam_index = classes.index("spam")
            spam_score = float(model.predict_proba([text])[0][spam_index])
            st.session_state["prediction"] = {
                "spam_score": spam_score,
                "threshold": threshold,
                "predicted_label": "spam" if spam_score >= threshold else "not_spam",
                "feedback_saved": False,
            }

result = st.session_state.get("prediction")
if result:
    if result["predicted_label"] == "spam":
        st.error("Likely spam")
    else:
        st.success("Likely not spam")
    st.metric("Model spam score", f"{result['spam_score']:.1%}")
    st.caption(f"Decision cutoff: {result['threshold']:.1%}. The score is a model estimate, not a guarantee.")
    if abs(result["spam_score"] - result["threshold"]) < LOW_MARGIN:
        st.warning("This result is close to the decision cutoff. Review the message carefully.")

    st.subheader("Help improve the detector")
    st.caption("Optional: corrections are saved on this computer without the message text. They are not used to retrain the model automatically.")
    if result["feedback_saved"]:
        st.success("Correction saved locally. Thanks for the feedback.")
    else:
        with st.form("feedback_form"):
            was_correct = st.radio("Was this prediction correct?", ["Yes", "No"], horizontal=True)
            corrected_label = st.selectbox("If it was wrong, what was the right label?", ["not_spam", "spam"], disabled=was_correct == "Yes")
            submitted = st.form_submit_button("Save feedback")
        if submitted:
            actual_label = result["predicted_label"] if was_correct == "Yes" else corrected_label
            FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
            exists = FEEDBACK_PATH.exists()
            with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=["timestamp_utc", "predicted_label", "correct_label", "spam_score", "threshold"])
                if not exists:
                    writer.writeheader()
                writer.writerow({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "predicted_label": result["predicted_label"],
                    "correct_label": actual_label,
                    "spam_score": f"{result['spam_score']:.6f}",
                    "threshold": f"{result['threshold']:.6f}",
                })
            result["feedback_saved"] = True
            st.rerun()

st.divider()
st.caption("Your message is processed locally by this app and is not saved. The model can make mistakes; don’t use it as the only basis for deleting or sharing a message.")
