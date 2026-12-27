import json
import os

CATEGORIES = [
    "IDEOLOGICAL-INEQUALITY",
    "STEREOTYPING-DOMINANCE",
    "OBJECTIFICATION",
    "SEXUAL-VIOLENCE",
    "MISOGYNY-NON-SEXUAL-VIOLENCE",
]

TEST_CASE = "EXIST2025"


def generate_hard(ids, preds, task, subtask):
    """
    Build a hard-label submission list.

    Parameters
    ----------
    ids      : list of str  — meme/video IDs
    preds    : list         — predicted labels
                             subtask 1/2: str per item
                             subtask 3: list[str] per item
    task     : int          — 2 (memes) or 3 (videos)
    subtask  : int          — 1, 2, or 3

    Returns
    -------
    list of dicts ready for json.dump
    """
    out = []
    for id_, pred in zip(ids, preds):
        if subtask == 3:
            value = pred if isinstance(pred, list) else list(pred)
        else:
            value = str(pred)
        out.append({"test_case": TEST_CASE, "id": str(id_), "value": value})
    return out


def generate_soft(ids, probas, label_names, task, subtask):
    """
    Build a soft-label submission list.

    Parameters
    ----------
    ids         : list of str
    probas      : np.array [N, n_classes]
    label_names : list of str — class names matching columns of probas
    task        : int
    subtask     : int

    Returns
    -------
    list of dicts ready for json.dump
    """
    out = []
    for id_, row in zip(ids, probas):
        value = {name: round(float(p), 4) for name, p in zip(label_names, row)}
        out.append({"test_case": TEST_CASE, "id": str(id_), "value": value})
    return out


def save_submission(records, out_dir, model_name, task, subtask, label_type):
    """
    Save submission JSON to out_dir/<model_name>_task<task>_<subtask>_<label_type>.json

    label_type : 'hard' or 'soft'
    """
    os.makedirs(out_dir, exist_ok=True)
    fname = f"{model_name}_task{task}_{subtask}_{label_type}.json"
    fpath = os.path.join(out_dir, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved: {fpath}  ({len(records)} records)")
    return fpath


def probas_to_multilabel_hard(probas, label_names, threshold=0.5):
    """
    Convert probability matrix to list of label lists using threshold.
    Used for Task 2.3 / 3.3 hard submission from soft classifier output.
    """
    result = []
    for row in probas:
        chosen = [name for name, p in zip(label_names, row) if p >= threshold]
        result.append(chosen)
    return result
