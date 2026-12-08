"""Fit the experimental head on PhysioNet EEGMMIDB runs 04, 08, 12."""

import argparse
import json
from subprocess import check_output

import mne
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from singlem_turns import (
    CLASS_NAMES, HEAD_PATH, LOCAL_HEAD_PATH, MODEL_RATE, RECORDINGS, ROOT,
    WINDOW_SECONDS, SingLEMEncoder, prepare_windows,
)

SOURCE_CHANNELS = ("O1", "T7", "T8", "O2")
LABELS = {"T0": "rest", "T1": "left", "T2": "right"}
DATA = ROOT / ".mi-model" / "eegmmidb"


def read_trials(subject, run):
    name = f"S{subject:03d}R{run:02d}.edf"
    path = DATA / name
    if not path.exists():
        url = f"https://physionet.org/files/eegmmidb/1.0.0/S{subject:03d}/{name}"
        data = check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "45", url])
        if len(data) < 100_000:
            raise ValueError(f"Unexpected EDF size: {name}")
        path.write_bytes(data)
    raw = mne.io.read_raw_edf(path, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    rate = int(raw.info["sfreq"])
    data = raw.get_data(picks=list(SOURCE_CHANNELS))
    size = WINDOW_SECONDS * rate
    windows, labels = [], []
    for event in raw.annotations:
        label = LABELS.get(event["description"])
        if label is None or event["duration"] < WINDOW_SECONDS + 0.5:
            continue
        start = int(round((event["onset"] + 0.5) * rate))
        if start + size <= data.shape[1]:
            windows.append(data[:, start:start + size])
            labels.append(label)
    if not windows:
        return np.empty((0, len(SOURCE_CHANNELS), WINDOW_SECONDS * MODEL_RATE), dtype=np.float32), np.empty(0, dtype=str)
    samples, valid = prepare_windows(np.asarray(windows), rate)
    return samples[valid], np.asarray(labels)[valid]


def main(subject_count):
    DATA.mkdir(parents=True, exist_ok=True)
    encoder = SingLEMEncoder()
    features, labels, subjects = [], [], []
    for subject in range(1, subject_count + 1):
        chunks = [read_trials(subject, run) for run in (4, 8, 12)]
        data = np.concatenate([chunk[0] for chunk in chunks])
        classes = np.concatenate([chunk[1] for chunk in chunks])
        if len(data):
            features.append(encoder.encode(data))
            labels.extend(classes)
            subjects.extend([subject] * len(data))
        if subject % 8 == 0:
            print(f"Готово участников: {subject}/{subject_count}", flush=True)
    fit_and_report(features, labels, subjects, HEAD_PATH, "subjects")


def main_local(min_per_class=5, holdout_first=False):
    encoder = SingLEMEncoder()
    features, labels, sessions = [], [], []
    for directory in sorted(RECORDINGS.glob("*")):
        chunks, classes = [], []
        for path in sorted(directory.glob("*.npz")):
            with np.load(path, allow_pickle=False) as trial:
                label = trial["label"].item()
                samples, valid = prepare_windows(trial["window"][None, ...], int(trial["rate"].item()))
            if label in CLASS_NAMES and valid[0]:
                chunks.append(samples)
                classes.append(label)
        if any(classes.count(label) < min_per_class for label in CLASS_NAMES):
            continue
        features.append(encoder.encode(np.concatenate(chunks)))
        labels.extend(classes)
        sessions.extend([directory.name] * len(classes))

    if len(features) < 2:
        raise SystemExit(f"Нужны две сессии, минимум {min_per_class} годных проб каждого класса в каждой")
    fit_and_report(features, labels, sessions, LOCAL_HEAD_PATH, "sessions", holdout_first=holdout_first)


def fit_and_report(features, labels, group_ids, head_path, group_type, *, holdout_first=False):
    x, y, groups = np.concatenate(features), np.asarray(labels), np.asarray(group_ids)
    if holdout_first:
        first_session = groups == np.unique(groups)[0]
        train = np.flatnonzero(~first_session)
        test = np.flatnonzero(first_session)
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train, test = next(splitter.split(x, y, groups))

    scale = StandardScaler().fit(x[train])
    head = LogisticRegression(class_weight="balanced", max_iter=500).fit(scale.transform(x[train]), y[train])
    predicted = head.predict(scale.transform(x[test]))
    scores = head.predict_proba(scale.transform(x[test]))
    top = np.sort(scores, axis=1)[:, -2:]
    turns = (predicted != "rest") & (top[:, 1] >= 0.65) & (top[:, 1] - top[:, 0] >= 0.15)
    left_right = y[test] != "rest"
    report = {
        f"training_{group_type}": len(np.unique(groups[train])),
        f"test_{group_type}": len(np.unique(groups[test])),
        "training_windows": len(train),
        "test_windows": len(test),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], predicted)),
        "confusion_left_right_rest": confusion_matrix(y[test], predicted, labels=CLASS_NAMES).tolist(),
        "correct_turn_fraction": float(np.mean((turns & (y[test] == predicted))[left_right])),
        "rest_false_turn_fraction": float(turns[~left_right].mean()),
    }
    order = [head.classes_.tolist().index(name) for name in CLASS_NAMES]
    np.savez(
        head_path, classes=CLASS_NAMES, mean=scale.mean_, scale=scale.scale_,
        weights=head.coef_[order], bias=head.intercept_[order],
    )
    print(json.dumps(report, indent=2))
    print(f"Классификатор сохранён в {head_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, default=32, choices=range(8, 110), metavar="8–109")
    parser.add_argument("--local", action="store_true", help="Обучить классификатор на записях Neiry")
    parser.add_argument("--min-per-class", type=int, default=5, help="Минимум годных проб каждого класса в сессии")
    parser.add_argument("--holdout-first", action="store_true", help="Оставить первую годную сессию для проверки")
    args = parser.parse_args()
    if args.min_per_class < 1:
        parser.error("--min-per-class должен быть положительным")
    if args.local:
        main_local(args.min_per_class, args.holdout_first)
    else:
        main(args.subjects)
