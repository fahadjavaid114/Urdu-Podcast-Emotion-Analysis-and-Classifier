# Urdu Podcast Emotion Analysis and Classifier

**Live demo:** [https://urdu-podcast-emotion-analysis-and-classifier-dkgh7mvjjwd8thvq6.streamlit.app/](https://urdu-podcast-emotion-analysis-and-classifier-dkgh7mvjjwd8thvq6.streamlit.app/)

This Streamlit app predicts emotions from Urdu podcast transcripts. It was built for Phase 2 of a Deep Learning course project.

## How to use the app

1. Upload a UTF-8 CSV containing clips from one episode.
2. Click **Predict emotions**.
3. Review the clip predictions, five-minute emotion shares, and clip timeline.
4. Click **Download predictions** to export the input rows with a `predicted_emotion` column.

| Required column | Contents |
| --- | --- |
| `start_s` | Clip start time in seconds, such as `12.5` |
| `transcript` | The text spoken in that clip |

## Model

Multilingual MiniLM converts each transcript into an embedding. A PyTorch classifier predicts one of seven emotions: anger, disgust, fear, happy, neutral, sad, or surprise. The deployed classifier was trained on Qwen labels using focal loss and class-balanced sampling. Predictions use the clip text, so vocal tone is unavailable to the model.

In a local CPU test with the model already loaded, the app processed **151 clips from a held-out episode in 15.2 seconds**. The exported CSV retained all 151 input rows.

## Local run setup

Clone this repository and open a terminal in its root folder. The local demo was tested with Python 3.13.

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The first prediction may download the pretrained MiniLM encoder. The classifier checkpoint and config are in `model/`. The instructor-provided dataset is kept outside this repository.
