"""Embedding and model-evaluation utilities shared by the notebook and app."""
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, recall_score
from sklearn.metrics import precision_recall_fscore_support

from data import HUMAN, QWEN, degradation

ENCODERS = ("FacebookAI/xlm-roberta-base", "microsoft/Multilingual-MiniLM-L12-H384")
SEEDS = (11, 23, 37)


def load_encoder(model_id, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoder = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return tokenizer, encoder


def encode(texts, tokenizer, encoder, device, batch_size=32, max_length=256,
           progress: Callable[[float], None] | None = None):
    import torch

    if not texts:
        raise ValueError("Text is required for embedding.")
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(device)
            hidden = encoder(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            blocks.append(torch.nn.functional.normalize(mean, dim=1).cpu().numpy())
            if progress:
                progress(min((start + batch_size) / len(texts), 1.0))
    return np.concatenate(blocks)


def embedding_cache(frame, model_id, cache_dir, device="cuda", variant="corrected"):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = frame.human_transcript.tolist()
    if variant != "corrected":
        texts = [degradation(text, variant) for text in texts]
    digest = hashlib.sha256()
    digest.update(f"{model_id}|{device}|256|mean-l2|{variant}".encode())
    for text in texts:
        raw = text.encode()
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    path = cache_dir / (digest.hexdigest() + ".npy")
    if path.exists():
        return np.load(path, allow_pickle=False)
    tokenizer, encoder = load_encoder(model_id, device)
    features = encode(texts, tokenizer, encoder, device)
    np.save(path, features, allow_pickle=False)
    return features


def scores(truth, guess, classes):
    if not len(truth):
        raise ValueError("Evaluation has no supported human-labeled clips.")
    return {
        "n": len(truth),
        "macro_f1": f1_score(truth, guess, labels=list(classes), average="macro", zero_division=0),
        "uar": recall_score(truth, guess, labels=list(classes), average="macro", zero_division=0),
    }


def details(truth, guess, classes):
    _, _, f1, support = precision_recall_fscore_support(truth, guess, labels=list(classes), zero_division=0)
    return (pd.DataFrame(confusion_matrix(truth, guess, labels=list(classes)), index=classes, columns=classes),
            pd.DataFrame({"class": classes, "f1": f1, "support": support}))


def label_agreement(frame):
    pairs = frame[frame.human.isin(QWEN) & frame.qwen.isin(QWEN)]
    return cohen_kappa_score(pairs.human, pairs.qwen, labels=list(QWEN)), len(pairs), details(pairs.human, pairs.qwen, QWEN)


def fit_logistic(features, labels, seed):
    start = time.perf_counter()
    model = LogisticRegression(solver="saga", max_iter=200, tol=0.001, random_state=seed)
    model.fit(features, labels)
    return model, time.perf_counter() - start


def class_probabilities(model, features, classes):
    values = model.predict_proba(features)
    result = np.zeros((len(features), len(classes)))
    for index, label in enumerate(model.classes_):
        result[:, classes.index(label)] = values[:, index]
    return result


def emotion_masks(frame, target, classes, split):
    training = frame.split.eq("train") & frame[target].isin(classes)
    evaluation = frame.split.eq(split) & frame.human.isin(classes)
    return training.to_numpy(), evaluation.to_numpy()


def score_genre(frame, features, seed, split="test"):
    known = frame.episode_genre.notna()
    classes = tuple(sorted(frame.loc[known, "episode_genre"].unique()))
    train = (frame.split.eq("train") & known).to_numpy()
    test = (frame.split.eq(split) & known).to_numpy()
    model, seconds = fit_logistic(features[train], frame.loc[train, "episode_genre"], seed)
    clips = frame.loc[test, ["episode", "segment_id", "episode_genre"]].reset_index(drop=True)
    prob = pd.DataFrame(class_probabilities(model, features[test], classes), columns=classes)
    truth = clips.episode_genre
    clip_predictions = prob.idxmax(axis=1)
    episodes = prob.groupby(clips.episode).mean().idxmax(axis=1)
    episode_truth = clips.groupby("episode").episode_genre.first().loc[episodes.index]
    clips["prediction"] = clip_predictions
    episode_rows = pd.DataFrame({"truth": episode_truth, "prediction": episodes})
    return {"clip": scores(truth, clip_predictions, classes),
            "episode": scores(episode_truth, episodes, classes), "seconds": seconds,
            "clip_rows": clips, "episode_rows": episode_rows, "classes": classes}


def export_linear_model(model, encoder_id, model_dir):
    """Export only weights and inference settings. The app expects a trusted local file."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(model_dir / "emotion_weights.npz", coefficients=model.coef_, intercept=model.intercept_)
    config = {"encoder": encoder_id, "classes": model.classes_.tolist(), "max_length": 256}
    (model_dir / "emotion_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def predict_linear(features, coefficients, intercept, classes):
    scores_ = features @ coefficients.T + intercept
    if len(classes) == 2 and scores_.shape[1] == 1:
        indices = (scores_[:, 0] > 0).astype(int)
    else:
        indices = scores_.argmax(axis=1)
    return np.asarray(classes)[indices]

