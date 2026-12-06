"""Streamlit entry point for a single podcast episode."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch

from models import encode, load_encoder

MODEL_DIR = Path(__file__).with_name("model")


@st.cache_resource
def get_model():
    config = json.loads((MODEL_DIR / "emotion_config.json").read_text(encoding="utf-8"))
    checkpoint = MODEL_DIR / "emotion_network.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    network = torch.jit.load(str(checkpoint), map_location="cpu").eval()
    return config, network, load_encoder(config["encoder"], "cpu")


def load_episode(payload):
    frame = pd.read_csv(BytesIO(payload), encoding="utf-8-sig", dtype={"transcript": str})
    missing = sorted({"start_s", "transcript"} - set(frame.columns))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("The CSV needs at least one clip.")
    times = pd.to_numeric(frame.start_s, errors="coerce")
    if (~np.isfinite(times) | times.lt(0)).any():
        raise ValueError("Every start_s value must be a nonnegative number of seconds.")
    if frame.transcript.fillna("").str.strip().eq("").any():
        raise ValueError("Each clip needs a transcript.")
    if "episode" in frame and frame.episode.nunique() > 1:
        raise ValueError("Upload one episode at a time.")
    return frame.assign(start_s=times)


def show_results(result, elapsed):
    st.caption(f"{len(result)} clips in {elapsed:.1f} seconds")
    st.dataframe(result[["start_s", "predicted_emotion", "transcript"]], hide_index=True)
    st.download_button("Download predictions", result.to_csv(index=False).encode("utf-8-sig"),
                       "emotion_predictions.csv", "text/csv")
    plot = result.assign(minute=result.start_s / 60, bin_min=(result.start_s // 300) * 5)
    share = pd.crosstab(plot.bin_min, plot.predicted_emotion, normalize="index")
    st.subheader("Emotion share by five-minute bin")
    st.line_chart(share, x_label="Minutes into the episode", y_label="Share of clips")
    st.subheader("Clip timeline")
    st.scatter_chart(plot, x="minute", y="predicted_emotion", color="predicted_emotion",
                     x_label="Minutes into the episode", y_label="Predicted emotion")


app_title = "Urdu Podcast Emotion Analysis and Classifier"
st.set_page_config(page_title=app_title, layout="wide")
st.title(app_title)
st.html("""
<style>
.st-key-episode_csv [data-testid="stFileUploaderDropzone"] {
    align-content: center;
    column-gap: 0.875rem;
    flex-wrap: wrap;
    justify-content: center;
    min-height: 7.5rem;
    padding: 0.875rem 1rem;
    row-gap: 0.5rem;
}
.st-key-episode_csv [data-testid="stFileUploaderDropzone"]::before {
    content: "Drag and drop your episode CSV here";
    flex: 0 0 100%;
    font-weight: 600;
    text-align: center;
}
</style>
""")
upload = st.file_uploader(
    "Podcast episode CSV",
    type="csv",
    key="episode_csv",
    help="Drag and drop one CSV or select Upload. Include start_s in seconds and a transcript for each clip.",
)
if upload is None:
    st.button("Predict emotions", type="primary", disabled=True)
else:
    payload = upload.getvalue()
    key = hashlib.sha256(payload).hexdigest()
    try:
        episode = load_episode(payload)
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
        st.stop()
    st.caption("Press Enter to predict emotions.")
    if st.button("Predict emotions", type="primary", shortcut="Enter"):
        bar = st.progress(0.0, "Loading model")
        start = time.perf_counter()
        try:
            config, network, (tokenizer, encoder) = get_model()
            features = encode(episode.transcript.tolist(), tokenizer, encoder, "cpu",
                              batch_size=16, max_length=config["max_length"],
                              progress=lambda value: bar.progress(value, "Predicting emotions"))
            with torch.inference_mode():
                class_ids = network(torch.as_tensor(features, dtype=torch.float32)).argmax(dim=1)
            predictions = [config["classes"][index] for index in class_ids.tolist()]
            st.session_state["predictions"] = key, episode.assign(predicted_emotion=predictions), time.perf_counter() - start
            bar.empty()
        except (FileNotFoundError, OSError) as exc:
            bar.empty()
            st.error("The trained model package is unavailable. Export the chosen checkpoint from the notebook first.")
            st.caption(str(exc))
    cached = st.session_state.get("predictions")
    if cached and cached[0] == key:
        show_results(cached[1], cached[2])

