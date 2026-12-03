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
BACK_THRESHOLD = 1e-11
TURN_HOLD_SECONDS = 0.2


class GyroClassifier:
    def __init__(self):
        self.start = None
        self.samples = [[], [], []]
        self.center = None
        self.axis = None
        self.left_sign = None
        self.threshold = None
        self.last = None
        self.direction = "ОЖИДАНИЕ"
        self.error = None
        self.candidate = None
        self.candidate_since = None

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
            else:
                self.calibrate()
        elif self.axis is not None:
            value = xyz[self.axis] - self.center[self.axis]
            candidate = ("ВЛЕВО" if value * self.left_sign > 0 else "ВПРАВО") if abs(value) > self.threshold else None
            if candidate != self.candidate:
                self.candidate = candidate
                self.candidate_since = now
            self.direction = candidate if candidate and now - self.candidate_since >= TURN_HOLD_SECONDS else "ПРЯМО"

    def calibrate(self):
        if any(len(part) < 5 for part in self.samples):
            self.error = "Мало данных для калибровки. Перезапусти программу."
            return
        rest, left, right = (np.asarray(part, dtype=float) for part in self.samples)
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
        strength, self.axis, self.left_sign = best
        noise = np.percentile(abs(rest[:, self.axis] - self.center[self.axis]), 95)
        self.threshold = max(strength * 0.8, noise * 5)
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
        return "Движение головы: " + self.direction


classifier = GyroClassifier()
mems = None
car = None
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
    alpha_axis = figure.axes[2]
    for line in alpha_axis.lines:
        if line.get_label() == "Порог":
            line.set_label("Стоп / вперёд")
    alpha_axis.axhline(BACK_THRESHOLD, color="#7B2CBF", linestyle="--", label="Назад / стоп")
    alpha_axis.legend(loc="upper left")
    figure.subplots_adjust(top=0.91)
    status = figure.text(0.5, 0.97, "Ждём данные", ha="center", va="top", fontsize=12)
    if car:
        figure.canvas.mpl_connect("key_press_event", lambda event: car.toggle() if event.key == " " else None)
    update_graphs = animation._func

    def update(frame):
        result = update_graphs(frame)
        now = time.monotonic()
        if eeg.device_connected.is_set() and eeg.alpha_times and now - (eeg.recording_started_at + eeg.alpha_times[-1]) < SIGNAL_TIMEOUT:
            alpha = eeg.alpha_values[-1]
            drive = "НАЗАД" if alpha < BACK_THRESHOLD else "ВПЕРЁД" if alpha >= eeg.ALPHA_THRESHOLD else "СТОП"
        else:
            drive = "НЕТ СИГНАЛА"
        gyro_fresh = classifier.axis is not None and classifier.last is not None and now - classifier.last < SIGNAL_TIMEOUT
        if car:
            ready = drive != "НЕТ СИГНАЛА" and gyro_fresh
            commands = {"ВПЕРЁД": "F", "НАЗАД": "B", "СТОП": "S"}
            direction = classifier.direction if gyro_fresh else "ПРЯМО"
            command = commands.get(drive, "S")
            if command != "S" and direction in ("ВЛЕВО", "ВПРАВО"):
                command = "L" if direction == "ВЛЕВО" else "R"
            car.set_command(command, ready)
            car_text = " | " + car.label()
        else:
            car_text = " | машинка не подключена"
        status.set_text(f"ЭЭГ: {drive} | {classifier.message(now)}{car_text}")
        return result + [status]

    animation._func = update
    return figure, animation


eeg.prepare_eeg_buffers = prepare
eeg.make_interface = interface

if __name__ == "__main__":
    if "--car" in sys.argv:
        from gyro_car_link import CarLink
        car = CarLink()
    try:
        eeg.main()
    finally:
        if car:
            car.close()
