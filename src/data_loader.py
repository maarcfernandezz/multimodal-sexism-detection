import json
import os
from collections import Counter
import pandas as pd
import numpy as np

CATEGORIES = [
    "IDEOLOGICAL-INEQUALITY",
    "STEREOTYPING-DOMINANCE",
    "OBJECTIFICATION",
    "SEXUAL-VIOLENCE",
    "MISOGYNY-NON-SEXUAL-VIOLENCE",
]


def _majority_vote(labels, options, tie_priority=None):
    """Return the most frequent label. On tie, prefer tie_priority[0] if given."""
    counts = Counter(labels)
    if not counts:
        return options[0]
    max_count = max(counts.values())
    candidates = [l for l in options if counts.get(l, 0) == max_count]
    if len(candidates) == 1:
        return candidates[0]
    if tie_priority:
        for p in tie_priority:
            if p in candidates:
                return p
    return candidates[0]


def _soft_labels(labels, classes):
    """Return dict {class: proportion} summing to 1."""
    n = len(labels)
    if n == 0:
        return {c: 0.0 for c in classes}
    counts = Counter(labels)
    return {c: round(counts.get(c, 0) / n, 4) for c in classes}


def _hard_multilabel(annotator_lists, threshold=0.5):
    """
    Return list of categories chosen by >= threshold fraction of annotators.
    annotator_lists: list of lists, each inner list contains category strings or ['-'].
    """
    n = len(annotator_lists)
    if n == 0:
        return []
    counts = Counter()
    for ann_labels in annotator_lists:
        for label in ann_labels:
            if label != "-":
                counts[label] += 1
    return [cat for cat in CATEGORIES if counts[cat] / n >= threshold]


def _soft_multilabel(annotator_lists):
    """
    Return dict {category: proportion} for each of the 5 categories.
    Proportion = fraction of annotators who included that category.
    """
    n = len(annotator_lists)
    if n == 0:
        return {cat: 0.0 for cat in CATEGORIES}
    counts = Counter()
    for ann_labels in annotator_lists:
        for label in ann_labels:
            if label != "-":
                counts[label] += 1
    return {cat: round(counts[cat] / n, 4) for cat in CATEGORIES}


def load_dataset(json_path, modality="meme"):
    """
    Load EXIST 2026 training or test JSON.

    Parameters
    ----------
    json_path : str
        Path to EXIST2026_training.json or EXIST2026_test_clean.json
    modality : str
        'meme' for Task 2.x  |  'video' for Task 3.x

    Returns
    -------
    pd.DataFrame with columns:
        id, lang, text, path, [hard/soft labels if training]
    """
    task = "2" if modality == "meme" else "3"
    path_key = "path_memes" if modality == "meme" else "path_video"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for entry in data.values():
        row = {
            "id": str(entry["id_EXIST"]),
            "lang": entry.get("lang", ""),
            "text": entry.get("text", "") or "",
            "path": entry.get(path_key, ""),
            "sensorial": entry.get("sensorial", {}),
        }

        lk = f"labels_task{task}"
        if f"{lk}_1" in entry:
            labels_1 = entry[f"{lk}_1"]
            labels_2 = entry[f"{lk}_2"]
            labels_3 = entry[f"{lk}_3"]

            # --- Task X.1: YES / NO ---
            hard_1 = _majority_vote(labels_1, ["YES", "NO"])
            soft_1 = _soft_labels(labels_1, ["YES", "NO"])

            # --- Task X.2: DIRECT / JUDGEMENTAL / NO ---
            # annotators use '-' for non-sexist; map to 'NO' for submission
            labels_2_mapped = ["NO" if l == "-" else l for l in labels_2]
            hard_2 = _majority_vote(
                labels_2_mapped,
                ["DIRECT", "JUDGEMENTAL", "NO"],
                tie_priority=["DIRECT", "JUDGEMENTAL", "NO"],
            )
            soft_2 = _soft_labels(labels_2_mapped, ["DIRECT", "JUDGEMENTAL", "NO"])

            # --- Task X.3: multi-label ---
            hard_3 = _hard_multilabel(labels_3, threshold=0.5)
            soft_3 = _soft_multilabel(labels_3)

            row.update(
                {
                    f"hard_{task}_1": hard_1,
                    f"soft_{task}_1": soft_1,
                    f"hard_{task}_2": hard_2,
                    f"soft_{task}_2": soft_2,
                    f"hard_{task}_3": hard_3,
                    f"soft_{task}_3": soft_3,
                    f"labels_{task}_1_raw": labels_1,
                    f"labels_{task}_2_raw": labels_2,
                    f"labels_{task}_3_raw": labels_3,
                }
            )

        rows.append(row)

    return pd.DataFrame(rows)


def get_hard_labels(df, task, subtask):
    """Return np.array of hard labels for (task, subtask) pair."""
    col = f"hard_{task}_{subtask}"
    return df[col].values


def get_soft_label_matrix(df, task, subtask):
    """
    Return np.array [N, n_classes] of soft label probabilities.
    Column order follows the class list for each subtask.
    """
    col = f"soft_{task}_{subtask}"
    if subtask == 1:
        classes = ["YES", "NO"]
    elif subtask == 2:
        classes = ["DIRECT", "JUDGEMENTAL", "NO"]
    else:
        classes = CATEGORIES

    matrix = np.array([[row[c] for c in classes] for row in df[col]])
    return matrix, classes
