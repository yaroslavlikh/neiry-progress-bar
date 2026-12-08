"""SingLEM features and a three-class linear head for the Neiry montage."""

from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest
from math import gcd
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".mi-model" / "upstream"
CHECKPOINT = UPSTREAM / "SingLEM" / "checkpoints" / "singlem_downstream_excluded.pt"
HEAD_PATH = Path(__file__).with_name("singlem-head.npz")
LOCAL_HEAD_PATH = ROOT / ".mi-model" / "neiry-head.npz"
FINETUNED_PATH = ROOT / ".mi-model" / "neiry-finetuned.pt"
RECORDINGS = ROOT / ".mi-model" / "recordings"
CHECKPOINT_SHA256 = "cb4c1b4f4a6fae99a984b883177e09b8c2fe44ed0d4c9a0ded3928dc425584bb"
CHANNELS = ("O1", "T3", "T4", "O2")
WINDOW_SECONDS = 3
MODEL_RATE = 128
ARTIFACT_LIMIT_V = 100e-6
RECORD_RETRY_SECONDS = 3.0
CLASS_NAMES = ("left", "right", "rest")


@lru_cache
def _bandpass(rate):
    return butter(4, (0.5, 45), fs=rate, btype="bandpass", output="sos")


def _filtered_windows(windows, rate):
    if windows.shape[1:] != (len(CHANNELS), WINDOW_SECONDS * rate):
        raise ValueError("Expected three seconds of all four EEG channels")
    finite = np.isfinite(windows)
    clean = sosfiltfilt(_bandpass(rate), np.where(finite, windows, 0), axis=-1)
    peaks = np.max(np.abs(clean), axis=-1)
    peaks[~finite.all(axis=-1)] = np.inf
    return clean, peaks


def prepare_windows(windows, rate):
    """Filter batches of (window, channel, sample) in volts."""
    clean, peaks = _filtered_windows(windows, rate)
    valid = (peaks <= ARTIFACT_LIMIT_V).all(axis=1)
    divisor = gcd(rate, MODEL_RATE)
    samples = resample_poly(clean, MODEL_RATE // divisor, rate // divisor, axis=-1)
    return (samples * 1e4).astype(np.float32), valid


class SingLEMEncoder:
    def __init__(self):
        import torch

        if not CHECKPOINT.is_file():
            raise FileNotFoundError("Веса SingLEM отсутствуют")
        with CHECKPOINT.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Контрольная сумма весов SingLEM не совпала")
        sys.path.insert(0, str(UPSTREAM))
        try:
            from SingLEM.model import Config, EEGEncoder
        finally:
            sys.path.remove(str(UPSTREAM))

        self.torch = torch
        # The short windows run efficiently on the laptop CPU.
        torch.set_num_threads(2)
        payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        config = Config()
        for name, value in payload["model_config"].items():
            setattr(config, name, value)
        config.mask_prob = 0.0
        self.model = EEGEncoder(config)
        self.model.load_state_dict(payload["encoder_state_dict"])
        self.model.eval()

    def encode(self, windows):
        x = self.torch.from_numpy(windows).reshape(-1, WINDOW_SECONDS, MODEL_RATE)
        with self.torch.inference_mode():
            features, _, _ = self.model(x)
        return features.reshape(len(windows), -1).numpy()


class SingLEMTurns:
    def __init__(self):
        self.personal = LOCAL_HEAD_PATH.is_file() or FINETUNED_PATH.is_file()
        self.finetuned = FINETUNED_PATH.is_file()
        if self.finetuned:
            self.encoder = SingLEMEncoder()
            self.head = self.encoder.torch.nn.Linear(4 * WINDOW_SECONDS * 16, 3)
            state = self.encoder.torch.load(FINETUNED_PATH, map_location="cpu", weights_only=True)
            if tuple(state["class_names"]) != CLASS_NAMES:
                raise ValueError("Неизвестные классы SingLEM")
            self.encoder.model.DimRedLayer.load_state_dict(state["projection"])
            self.head.load_state_dict(state["head"])
            self.head.eval()
            return
        with np.load(LOCAL_HEAD_PATH if self.personal else HEAD_PATH, allow_pickle=False) as head:
            if tuple(head["classes"]) != CLASS_NAMES:
                raise ValueError("Неизвестные классы SingLEM")
            self.mean = head["mean"]
            self.scale = head["scale"]
            self.weights = head["weights"]
            self.bias = head["bias"]
        self.encoder = SingLEMEncoder()

    def predict(self, window, rate):
        samples, valid = prepare_windows(np.asarray(window)[None, ...], rate)
        if not valid[0]:
            return None
        features = self.encoder.encode(samples)[0]
        if self.finetuned:
            with self.encoder.torch.inference_mode():
                logits = self.head(self.encoder.torch.from_numpy(features)).numpy()
        else:
            logits = self.weights @ ((features - self.mean) / self.scale) + self.bias
        if not np.isfinite(logits).all():
            return None
        scores = np.exp(logits - logits.max())
        return tuple(scores / scores.sum())


class TrialRecorder:
    """Save an EEG window after a one-second pause following the label key."""

    KEYS = {"1": ("left", "Левая рука"), "2": ("right", "Правая рука"), "3": ("rest", "Покой")}

    def __init__(self):
        session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory = RECORDINGS / session
        self.capture_from = None
        self.label = None
        self.display_label = None
        self.count = 0
        self.message = "Запись: 1 — левая, 2 — правая, 3 — покой"

    def request(self, key, now):
        if key in self.KEYS and self.capture_from is None:
            self.label, self.display_label = self.KEYS[key]
            self.capture_from = now + 1.0
            self.message = f"{self.display_label} · приготовься"

    def update(self, now, rate, buffers, last_sample_at):
        if self.capture_from is None or now < self.capture_from:
            return self.message
        capture_until = self.capture_from + WINDOW_SECONDS
        remaining = capture_until - now
        if remaining > 0:
            return f"{self.display_label} · осталось {remaining:.1f} с"

        issue = None
        if (
            not buffers
            or last_sample_at is None
            or last_sample_at < capture_until
            or now - last_sample_at > 0.5
            or any(len(buffer) < buffer.maxlen for buffer in buffers)
        ):
            issue = "нет непрерывной ЭЭГ"
        else:
            window = np.array(buffers)
            _, peaks = _filtered_windows(window[None, ...], rate)
            channel = int(np.argmax(peaks[0]))
            peak = peaks[0, channel]
            if not np.isfinite(peak):
                issue = f"{CHANNELS[channel]}: нет корректного сигнала"
            elif peak > ARTIFACT_LIMIT_V:
                issue = f"{CHANNELS[channel]}: {peak * 1e6:.0f} мкВ (лимит {ARTIFACT_LIMIT_V * 1e6:.0f})"

        if issue is not None:
            if now < capture_until + RECORD_RETRY_SECONDS:
                return f"Держи состояние · {issue}"
            self.capture_from = None
            self.message = f"Проба пропущена · {issue}"
            return self.message

        self.capture_from = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{self.count:03d}-{self.label}.npz"
            np.savez(path, window=window, rate=rate, label=self.label)
            self.count += 1
            self.message = f"Записано проб: {self.count} · 1 / 2 / 3"
        except OSError as error:
            self.message = "Не удалось сохранить пробу"
            print(error)
        return self.message
