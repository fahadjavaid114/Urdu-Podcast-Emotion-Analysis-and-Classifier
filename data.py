"""Read the instructor's release and audit the rows used in each analysis."""
import csv
from io import StringIO
from pathlib import Path
import re

import numpy as np
import pandas as pd

QWEN = ("anger", "disgust", "fear", "happy", "neutral", "sad", "surprise")
HUMAN = tuple(sorted((*QWEN, "contempt", "excited", "hopeful", "sarcastic", "sympathetic")))
GENRES = (
    "business", "crime", "education", "fitness", "food", "health",
    "information technology", "music", "politics", "religious",
    "showbiz", "social cultural issues", "sports", "traveling",
)
EMOTION_ALIASES = {"happiness": "happy", "sadness": "sad"}
GENRE_ALIASES = {
    "religion": "religious", "social cultural issuses": "social cultural issues",
    "society & culture": "social cultural issues", "religious & spirtuality": "religious",
}
REVIEWED = {"true", "yes", "1", "done"}
REQUIRED = {"episode", "segment_id", "start_s", "human_transcript",
            "human_label", "llm_label", "genre", "reviewed"}


def normalize(value):
    return " ".join(str(value).strip().casefold().split())


def safe_bytes(path):
    return (Path("\\\\?\\" + str(path.absolute())) if __import__("os").name == "nt"
            else path).read_bytes()


def load_release(directory):
    directory = Path(directory)
    files = sorted(directory.rglob("*.csv"))
    if not files:
        raise ValueError(f"No CSV files found in {directory}")

    rows, invalid = [], 0
    for path in files:
        stream = StringIO(safe_bytes(path).decode("utf-8-sig"), newline="")
        reader = csv.DictReader(stream, strict=True)
        if not REQUIRED <= {name.strip().lower() for name in reader.fieldnames or []}:
            raise ValueError(f"Unexpected headers in {path.name}")
        for number, source in enumerate(reader, 2):
            if None in source or any(value is None for value in source.values()):
                raise ValueError(f"Invalid CSV shape in {path.name}, row {number}")
            row = {key.strip().lower(): value for key, value in source.items()}
            if not row["episode"].strip() or not row["segment_id"].strip():
                invalid += 1
                continue
            row["episode"] = normalize(row["episode"])
            row["segment_id"] = normalize(row["segment_id"])
            row["source_file"] = path.name
            rows.append(row)
    raw = pd.DataFrame(rows)
    keys = ["episode", "segment_id"]
    duplicates = raw[raw.duplicated(keys, keep=False)].copy()
    compare = ["start_s", "human_transcript", "human_label", "llm_label", "genre", "reviewed"]
    conflicts = set()
    for (episode, _), group in duplicates.groupby(keys):
        if any(group[column].nunique(dropna=False) > 1 for column in compare):
            conflicts.add(episode)

    frame = raw.loc[~raw.episode.isin(conflicts)].drop_duplicates(keys).copy()
    frame["start_seconds"] = pd.to_numeric(frame.start_s, errors="coerce")
    frame["order"] = pd.to_numeric(frame.segment_id, errors="coerce")
    timeline_invalid = int((frame.start_seconds.isna() | frame.start_seconds.lt(0)).sum())
    text_invalid = int(frame.human_transcript.str.strip().eq("").sum())
    usable = frame.start_seconds.notna() & frame.start_seconds.ge(0) & frame.human_transcript.str.strip().ne("")
    frame = frame.loc[usable].sort_values(["episode", "start_seconds", "order"]).reset_index(drop=True)

    for source, dest in [("llm_label", "qwen"), ("human_label", "human")]:
        frame[dest] = frame[source].map(normalize).replace(EMOTION_ALIASES)
    qwen_invalid = int((~frame.qwen.isin(QWEN)).sum())
    human_invalid = int((~frame.human.isin(HUMAN)).sum())
    review = frame.reviewed.map(normalize).isin(REVIEWED)
    frame["qwen"] = frame.qwen.where(frame.qwen.isin(QWEN))
    frame["human"] = frame.human.where(frame.human.isin(HUMAN) & review)
    frame["genre_candidate"] = frame.genre.map(normalize).replace(GENRE_ALIASES)
    observed = frame.groupby("episode").genre_candidate.agg(lambda values: sorted(set(values) - {""}))

    # Use a genre only when the episode has a single accepted value.
    assignment = observed.map(lambda values: values[0] if len(values) == 1 and values[0] in GENRES else None)
    frame["episode_genre"] = frame.episode.map(assignment)
    audit = {
        "files": len(files), "raw_rows_with_ids": len(raw), "rows_without_ids": invalid,
        "raw_episodes": int(raw.episode.nunique()),
        "duplicate_clip_keys": len(duplicates.drop_duplicates(keys)),
        "conflicting_episodes": sorted(conflicts),
        "rows_removed_from_conflicting_episodes": int(raw.episode.isin(conflicts).sum()),
        "invalid_time_rows": timeline_invalid, "blank_transcript_rows": text_invalid,
        "usable_rows": len(frame), "usable_episodes": int(frame.episode.nunique()),
        "qwen_labels_missing_or_outside_taxonomy": qwen_invalid,
        "human_labels_missing_or_outside_taxonomy": human_invalid,
        "human_labels_eligible_with_review_flag": int(frame.human.notna().sum()),
        "episode_genre_support": assignment.value_counts().sort_index().to_dict(),
        "episodes_without_resolved_genre": int(assignment.isna().sum()),
        "original_transcript_column": "transcript" in raw,
        "llm_genre_column": "llm_genre" in raw,
    }
    genre_review = observed[assignment.isna()].rename("observed_values")
    return frame, audit, genre_review


def assign_splits(frame, seed=2026):
    """Keep every episode intact and try to support each genre in each split."""
    rng = np.random.default_rng(seed)
    episodes = frame[["episode", "episode_genre"]].drop_duplicates()
    assignments = {}
    for _, group in episodes.groupby("episode_genre", dropna=False, sort=True):
        episode_ids = sorted(group.episode)
        rng.shuffle(episode_ids)
        count = len(episode_ids)
        test_size = max(1, round(count * 0.15)) if count >= 2 else 0
        val_size = max(1, round(count * 0.15)) if count >= 3 else 0
        for index, episode in enumerate(episode_ids):
            label = "test" if index < test_size else "validation" if index < test_size + val_size else "train"
            assignments[episode] = label
    return frame.assign(split=frame.episode.map(assignments))


def degradation(text, rule):
    """Create a disclosed perturbation of corrected text for robustness testing."""
    words = text.split()
    if not words:
        return text
    if rule == "repeat_word":
        position = len(words) // 2
        words.insert(position, words[position])
    elif rule == "repeat_phrase":
        start = len(words) // 3
        words[start:start] = words[start:start + 3]
    elif rule == "punctuation":
        return re.sub(r"[,.;:!?،۔؛؟]", "", text)
    else:
        raise ValueError(f"Unknown perturbation: {rule}")
    return " ".join(words)

