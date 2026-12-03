"""Эксперимент: прогресс по ЭЭГ и направления по движениям головы."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from CapsuleSDK.MEMS import MEMS
from lesson_2 import eeg_progressbar_control as eeg


# При отсутствии свежих данных не показываем старое направление как текущее.
SIGNAL_TIMEOUT = 2.0


class GyroClassifier:
    def __init__(self):
        self.start = None
        self.samples = [[], [], [], []]
        self.center = None
        self.axis = None
        self.left_sign = None
        self.threshold = None
        self.back_axis = None
        self.back_sign = None
        self.back_threshold = None
        self.last = None
        self.direction = "ОЖИДАНИЕ"
        self.error = None

    def update(self, now, xyz):
        if self.start is None:
            self.start = now
        self.last = now
        elapsed = now - self.start
        if self.axis is None and self.error is None:
            if elapsed < 4:
                self.samples[0].append(xyz)
            elif elapsed < 9:
                self.samples[1].append(xyz)
            elif elapsed < 12:
                pass
            elif elapsed < 17:
                self.samples[2].append(xyz)
            elif elapsed < 20:
                pass
            elif elapsed < 25:
                self.samples[3].append(xyz)
            else:
                self.calibrate()
        elif self.axis is not None:
            value = xyz[self.axis] - self.center[self.axis]
            back_value = xyz[self.back_axis] - self.center[self.back_axis]
            if back_value * self.back_sign > self.back_threshold:
                self.direction = "НАЗАД"
            elif abs(value) > self.threshold:
                self.direction = "ВЛЕВО" if value * self.left_sign > 0 else "ВПРАВО"
            else:
                self.direction = "ПРЯМО"

    def calibrate(self):
        if any(len(part) < 5 for part in self.samples):
            self.error = "Мало данных для калибровки. Перезапусти программу."
            return
        rest, left, right, back = (np.asarray(part, dtype=float) for part in self.samples)
        self.center = np.median(rest, axis=0)
        left_delta = left - self.center
        right_delta = right - self.center
        best = None
        for axis in range(3):
            for sign in (-1, 1):
                lval = np.percentile(left_delta[:, axis] * sign, 95)
                rval = np.percentile(-right_delta[:, axis] * sign, 95)
                noise = np.percentile(abs(rest[:, axis] - self.center[axis]), 95)
                strength = min(lval, rval)
                if strength > max(noise * 3, 1e-6) and (best is None or strength > best[0]):
                    best = (strength, axis, sign)
        if best is None:
            self.error = "Повороты не различимы. Перезапусти и поверни голову медленнее."
            return
        strength, axis, left_sign = best
        back_delta = back - self.center
        back_best = None
        for candidate in range(3):
            if candidate == axis:
                continue
            noise = np.percentile(abs(rest[:, candidate] - self.center[candidate]), 95)
            for sign in (-1, 1):
                amplitude = np.percentile(back_delta[:, candidate] * sign, 95)
                if amplitude > max(noise * 3, 1e-6) and (back_best is None or amplitude > back_best[0]):
                    back_best = (amplitude, candidate, sign)
        if back_best is None:
            self.error = "Движение назад не различимо. Перезапусти калибровку."
            return
        self.axis, self.left_sign = axis, left_sign
        self.threshold = strength * 0.5
        back_strength, self.back_axis, self.back_sign = back_best
        self.back_threshold = back_strength * 0.5
        self.direction = "ПРЯМО"

    def message(self, now):
        if self.start is None or self.last is None or now - self.last > SIGNAL_TIMEOUT:
            return "Нет данных гироскопа"
        if self.error:
            return self.error
        elapsed = now - self.start
        if elapsed < 4:
            return "Калибровка: держи голову прямо"
        if elapsed < 9:
            return "Калибровка: медленно поверни голову ВЛЕВО"
        if elapsed < 12:
            return "Верни голову прямо и остановись"
        if elapsed < 17:
            return "Калибровка: медленно поверни голову ВПРАВО"
        if elapsed < 20:
            return "Верни голову прямо и остановись"
        if elapsed < 25:
            return "Калибровка: плавно отклони голову НАЗАД"
        return "Движение головы: " + self.direction


classifier = GyroClassifier()
mems = None
original_prepare = eeg.prepare_eeg_buffers
original_interface = eeg.make_interface


def on_mems(_mems, data):
    now = time.monotonic()
    for i in range(len(data)):
        gyro = data.get_gyroscope(i)
        classifier.update(now, (gyro.x, gyro.y, gyro.z))


def prepare():
    global mems
    original_prepare()
    mems = MEMS(eeg.device, eeg.locator.get_lib())
    mems.set_on_update(on_mems)


def interface():
    figure, animation = original_interface()
    figure.subplots_adjust(top=0.91)
    status = figure.text(0.5, 0.97, "Ждём данные гироскопа", ha="center", va="top", fontsize=14)
    update_graphs = animation._func

    def update(frame):
        result = update_graphs(frame)
        status.set_text(classifier.message(time.monotonic()))
        return result + [status]

    animation._func = update
    return figure, animation


eeg.prepare_eeg_buffers = prepare
eeg.make_interface = interface

if __name__ == "__main__":
    eeg.main()
