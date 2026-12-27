import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ET_FEATURES = [
    "reaction_time",
    "3d_eye_states_pupil diameter left [mm]_mean",
    "3d_eye_states_pupil diameter left [mm]_std",
    "3d_eye_states_pupil diameter left [mm]_max",
    "3d_eye_states_pupil diameter left [mm]_min",
    "3d_eye_states_pupil diameter right [mm]_mean",
    "3d_eye_states_pupil diameter right [mm]_std",
    "3d_eye_states_pupil diameter right [mm]_max",
    "3d_eye_states_pupil diameter right [mm]_min",
    "blinks_duration_mean_ns",
    "blinks_duration_std_ns",
    "blinks_duration_max_ns",
    "blinks_duration_min_ns",
    "blinks_count",
    "fixations_duration_mean_ns",
    "fixations_duration_std_ns",
    "fixations_duration_max_ns",
    "fixations_duration_min_ns",
    "fixations_count",
    "saccades_duration_mean_ns",
    "saccades_duration_std_ns",
    "saccades_duration_max_ns",
    "saccades_duration_min_ns",
    "saccades_count",
]

HR_FEATURES = [
    "garmin_hr_mean",
    "garmin_hr_std",
    "garmin_hr_max",
    "garmin_hr_min",
]

EEG_BANDS = ["Delta_power", "Theta_power", "Alpha_power", "Beta_power", "Gamma_power"]
EEG_FEATURES = [f"EXG_Channel_{ch}_{band}" for ch in range(16) for band in EEG_BANDS]

ALL_SENSOR_FEATURES = ET_FEATURES + HR_FEATURES + EEG_FEATURES  # 108 total


def _extract_modality_features(sensorial, modality, feat_list):
    """
    Average sensor features across available users for one modality.
    Returns np.array of shape (len(feat_list),), with NaN where data is missing.
    """
    if not sensorial or "modalities" not in sensorial:
        return np.full(len(feat_list), np.nan)

    mod_data = sensorial["modalities"].get(modality, {})
    by_user = mod_data.get("by_user", {})

    if not by_user:
        return np.full(len(feat_list), np.nan)

    user_vectors = []
    for user_dict in by_user.values():
        if user_dict is None:
            continue
        vec = np.array([
            float(user_dict[f]) if f in user_dict and user_dict[f] is not None else np.nan
            for f in feat_list
        ])
        user_vectors.append(vec)

    if not user_vectors:
        return np.full(len(feat_list), np.nan)

    stacked = np.stack(user_vectors, axis=0)
    return np.nanmean(stacked, axis=0)


def extract_sensor_features(df):
    """
    Extract ET + HR + EEG features for each row in df.

    Parameters
    ----------
    df : pd.DataFrame with 'sensorial' column (dict per row)

    Returns
    -------
    np.array of shape [N, 108] — raw, not yet normalized.
    """
    rows = []
    for sensorial in df["sensorial"]:
        et_vec = _extract_modality_features(sensorial, "ET", ET_FEATURES)
        hr_vec = _extract_modality_features(sensorial, "HR", HR_FEATURES)
        eeg_vec = _extract_modality_features(sensorial, "EEG", EEG_FEATURES)
        rows.append(np.concatenate([et_vec, hr_vec, eeg_vec]))

    return np.stack(rows, axis=0)


def fit_impute_normalize(X_train, X_test=None):
    """
    Impute NaN with column median (fitted on train), then StandardScaler.

    Returns
    -------
    X_train_proc, X_test_proc (or None), scaler
    """
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    def impute(X):
        X = X.copy()
        for j in range(X.shape[1]):
            mask = np.isnan(X[:, j])
            X[mask, j] = medians[j]
        return X

    X_train_imp = impute(X_train)
    scaler = StandardScaler()
    X_train_proc = scaler.fit_transform(X_train_imp)

    X_test_proc = None
    if X_test is not None:
        X_test_imp = impute(X_test)
        X_test_proc = scaler.transform(X_test_imp)

    return X_train_proc, X_test_proc, scaler
