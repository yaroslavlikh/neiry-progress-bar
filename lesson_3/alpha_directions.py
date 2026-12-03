from collections import deque
from pathlib import Path
import sys
import threading
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device, Device_Connection_Status
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType


DEVICE_TYPE = DeviceType.Band
BIPOLAR_CHANNELS = False
TARGET_SERIAL = "822580"
EEG_SECONDS = 5
PSD_MAX_HZ = 40
ALPHA_LOW_HZ = 8
ALPHA_HIGH_HZ = 13
ALPHA_HISTORY_SECONDS = 20
ALPHA_THRESHOLD = 3.55e-11
PROGRESS_STEP_UP = 2
PROGRESS_STEP_DOWN = 1
UPDATE_MS = 100
SLOT_SECONDS = 4
HOLD_SECONDS = 1.5
RELEASE_SECONDS = 2
PULSE_SECONDS = 0.6
SIGNAL_TIMEOUT = 2
CAR_SPEED = 40
DIRECTIONS = (("F", "ВПЕРЁД"), ("L", "ВЛЕВО"), ("R", "ВПРАВО"), ("B", "НАЗАД"))

locator = None
device = None
channel_names = []
eeg_buffers = []
sample_rate = 250.0
psd_frequencies = np.array([])
psd_values = []
alpha_times = deque()
alpha_values = deque()
progress = 0.0
recording_started_at = 0.0
last_psd_at = 0.0
car = None
device_found = threading.Event()
device_connected = threading.Event()


class DirectionSelector:
    def __init__(self, now):
        self.reset(now)

    def reset(self, now):
        self.armed = False
        self.low_since = None
        self.high_since = None
        self.scan_started = now

    def update(self, now, active):
        if not active:
            self.high_since = None
            if self.low_since is None:
                self.low_since = now
            if not self.armed and now - self.low_since >= RELEASE_SECONDS:
                self.armed = True
                self.scan_started = now
            return None
        self.low_since = None
        if not self.armed:
            return None
        if self.high_since is None:
            self.high_since = now
        if now - self.high_since >= HOLD_SECONDS:
            command = DIRECTIONS[int((self.high_since - self.scan_started) // SLOT_SECONDS) % len(DIRECTIONS)][0]
            self.reset(now)
            return command
        return None

    def message(self, now):
        if not self.armed:
            return "Опусти сигнал ниже порога на 2 секунды, чтобы начать выбор"
        slot_time = self.high_since if self.high_since is not None else now
        label = DIRECTIONS[int((slot_time - self.scan_started) // SLOT_SECONDS) % len(DIRECTIONS)][1]
        return f"Выбор: {label} — подними сигнал и удерживай 1,5 секунды"


def on_devices(current_locator, devices, fail_reason):
    global device

    if len(devices) == 0:
        print("Capsule не найдена. Причина:", fail_reason.value)
        return

    selected = None
    for index in range(len(devices)):
        info = devices[index]
        print(f"{index + 1}. {info.get_name()} | {info.get_serial()}")

        if TARGET_SERIAL is None and selected is None:
            selected = info
        elif info.get_serial() == TARGET_SERIAL:
            selected = info

    if selected is None:
        print("Устройство с указанным серийным номером не найдено")
        return

    device = Device(current_locator, selected.get_serial(), current_locator.get_lib())
    device_found.set()


def on_connection(_device, status):
    value = status.value if hasattr(status, "value") else status
    names = {
        Device_Connection_Status.Device_ConnectionState_Disconnected: "отключено",
        Device_Connection_Status.Device_ConnectionState_Connected: "подключено",
        Device_Connection_Status.Device_ConnectionState_UnsupportedConnection: "не поддерживается",
    }
    print("Статус подключения:", names.get(value, value))

    if value == Device_Connection_Status.Device_ConnectionState_Connected:
        device_connected.set()
    else:
        device_connected.clear()


def on_eeg(_device, eeg):
    for sample_index in range(eeg.get_samples_count()):
        for channel_index in range(eeg.get_channels_count()):
            value = eeg.get_processed_value(channel_index, sample_index)
            eeg_buffers[channel_index].append(value)


def calculate_alpha_power(frequencies, spectra):
    alpha_mask = (
        (frequencies >= ALPHA_LOW_HZ)
        & (frequencies <= ALPHA_HIGH_HZ)
    )

    if np.count_nonzero(alpha_mask) < 2:
        return 0.0

    channel_powers = [
        np.trapezoid(spectrum[alpha_mask], frequencies[alpha_mask])
        for spectrum in spectra
    ]
    return float(np.mean(channel_powers))


def on_psd(_device, psd):
    global psd_frequencies, psd_values, progress, last_psd_at

    frequencies_count = psd.get_frequencies_count()
    psd_frequencies = np.array([
        psd.get_frequency(index)
        for index in range(frequencies_count)
    ])
    psd_values = [
        np.array([
            psd.get_psd(channel_index, frequency_index)
            for frequency_index in range(frequencies_count)
        ])
        for channel_index in range(psd.get_channels_count())
    ]

    last_psd_at = time.monotonic()
    alpha_power = calculate_alpha_power(psd_frequencies, psd_values)
    elapsed = time.monotonic() - recording_started_at
    alpha_times.append(elapsed)
    alpha_values.append(alpha_power)

    while alpha_times and elapsed - alpha_times[0] > ALPHA_HISTORY_SECONDS:
        alpha_times.popleft()
        alpha_values.popleft()

    if alpha_power >= ALPHA_THRESHOLD:
        progress += PROGRESS_STEP_UP
    else:
        progress -= PROGRESS_STEP_DOWN
    progress = float(np.clip(progress, 0, 100))


def wait_for(event, timeout):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        locator.update()
        if event.is_set():
            return True
        time.sleep(0.02)

    return False


def prepare_eeg_buffers():
    global channel_names, eeg_buffers, sample_rate

    channels = device.get_channel_names()
    channel_names = [
        channels.get_name_by_index(index)
        for index in range(len(channels))
    ]
    sample_rate = device.get_eeg_sample_rate()
    buffer_size = int(sample_rate * EEG_SECONDS)
    eeg_buffers = [deque(maxlen=buffer_size) for _ in channel_names]

    print("Частота дискретизации:", sample_rate, "Гц")
    print("Каналы:", ", ".join(channel_names))
    print("Порог альфа-мощности:", ALPHA_THRESHOLD, "В²")


def make_interface():
    figure, axes = plt.subplots(
        4,
        1,
        figsize=(11, 11),
        gridspec_kw={"height_ratios": [2, 2, 1.4, 0.6]},
    )
    eeg_axis, psd_axis, alpha_axis, progress_axis = axes
    eeg_lines = [eeg_axis.plot([], [], label=name)[0] for name in channel_names]
    psd_lines = [psd_axis.plot([], [], label=name)[0] for name in channel_names]
    alpha_line = alpha_axis.plot([], [], color="#4C78A8", linewidth=2)[0]
    alpha_text = alpha_axis.text(0.99, 0.92, "", ha="right", transform=alpha_axis.transAxes)
    progress_bar = progress_axis.barh(0, 0, color="#4C78A8", height=0.55)[0]
    progress_text = progress_axis.text(50, 0, "0 %", ha="center", va="center")

    eeg_axis.set_title("ЭЭГ")
    eeg_axis.set_xlabel("Время, с")
    eeg_axis.set_ylabel("Амплитуда, В")
    eeg_axis.set_xlim(-EEG_SECONDS, 0)
    eeg_axis.grid(alpha=0.2)
    eeg_axis.legend(loc="upper left", ncols=2)

    psd_axis.set_title("Спектральная плотность мощности")
    psd_axis.set_xlabel("Частота, Гц")
    psd_axis.set_ylabel("PSD, В²/Гц")
    psd_axis.set_xlim(0, PSD_MAX_HZ)
    psd_axis.set_yscale("log")
    psd_axis.set_ylim(1e-15, 1e-6)
    psd_axis.axvspan(ALPHA_LOW_HZ, ALPHA_HIGH_HZ, color="#F2CF5B", alpha=0.25)
    psd_axis.grid(alpha=0.2)
    psd_axis.legend(loc="upper right", ncols=2)

    alpha_axis.set_title("Средняя мощность альфа-ритма")
    alpha_axis.set_xlabel("Время, с")
    alpha_axis.set_ylabel("Мощность, В²")
    alpha_axis.set_xlim(0, ALPHA_HISTORY_SECONDS)
    alpha_axis.axhline(
        ALPHA_THRESHOLD,
        color="#E45756",
        linestyle="--",
        label="Порог",
    )
    alpha_axis.grid(alpha=0.2)
    alpha_axis.legend(loc="upper left")

    progress_axis.set_title("Прогресс")
    progress_axis.set_xlim(0, 100)
    progress_axis.set_ylim(-0.5, 0.5)
    progress_axis.set_yticks([])
    progress_axis.grid(axis="x", alpha=0.2)
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    direction_text = figure.text(0.5, 0.015, "Ждём сигнал", ha="center", fontsize=12)
    selected_text = figure.text(0.5, 0.975, "", ha="center", fontsize=14)
    selector = DirectionSelector(time.monotonic())
    moving_until = 0.0

    def update(_frame):
        nonlocal moving_until
        locator.update()

        for line, buffer in zip(eeg_lines, eeg_buffers):
            values = np.asarray(buffer)
            times = np.arange(-len(values), 0) / sample_rate
            line.set_data(times, values)

        eeg_axis.relim()
        eeg_axis.autoscale_view(scalex=False, scaley=True)

        for line, values in zip(psd_lines, psd_values):
            positive_values = np.maximum(values, np.finfo(float).tiny)
            line.set_data(psd_frequencies, positive_values)

        if psd_values:
            psd_axis.relim()
            psd_axis.autoscale_view(scalex=False, scaley=True)

        if alpha_values:
            times = np.asarray(alpha_times)
            values = np.asarray(alpha_values)
            alpha_line.set_data(times, values)
            alpha_text.set_text(f"{values[-1]:.3e} В²")
            alpha_axis.set_xlim(
                max(0, times[-1] - ALPHA_HISTORY_SECONDS),
                max(ALPHA_HISTORY_SECONDS, times[-1]),
            )
            alpha_axis.relim()
            alpha_axis.autoscale_view(scalex=False, scaley=True)

            active = values[-1] >= ALPHA_THRESHOLD
            progress_bar.set_color("#54A24B" if active else "#4C78A8")

        now = time.monotonic()
        fresh = device_connected.is_set() and last_psd_at > 0 and now - last_psd_at < SIGNAL_TIMEOUT
        if not fresh:
            selector.reset(now)
            if moving_until and car:
                car.send("S")
            moving_until = 0
            direction_text.set_text("Нет свежего сигнала — остановка")
        else:
            command = selector.update(now, alpha_values[-1] >= ALPHA_THRESHOLD)
            direction_text.set_text(selector.message(now))
            if command:
                selected_text.set_text("Выбрано: " + dict(DIRECTIONS)[command])
                if car:
                    car.send(f"{command},{CAR_SPEED}")
                    moving_until = now + PULSE_SECONDS
            if moving_until and now >= moving_until:
                car.send("S")
                moving_until = 0

        progress_bar.set_width(progress)
        progress_text.set_text(f"{progress:.0f} %")
        return eeg_lines + psd_lines + [
            alpha_line,
            alpha_text,
            progress_bar,
            progress_text,
        ]

    animation = FuncAnimation(
        figure,
        update,
        interval=UPDATE_MS,
        blit=False,
        cache_frame_data=False,
    )
    return figure, animation


def main():
    global locator, recording_started_at, car

    if "--car" in sys.argv:
        from final_mvp import BleCarController

        class CarController(BleCarController):
            async def send_async(self, command):
                if self.client is None or not self.client.is_connected:
                    print("Связь с машинкой потеряна. Перезапусти программу.")
                    return
                await super().send_async(command)

        car = CarController()
        try:
            car.connect()
            car.send("S", wait=True)
        except Exception:
            car.close()
            car = None
            raise

    library = "CapsuleClient.dll" if sys.platform.startswith("win") else "libCapsuleClient.dylib"
    capsule = Capsule(str(ROOT / "CapsuleSDK" / library))
    capsule.set_log_level(Capsule_Log_Level.Error)
    locator = DeviceLocator(capsule.get_lib())
    locator.set_on_devices_list(on_devices)

    print("Ищем...")
    locator.request_devices(DEVICE_TYPE, 15)
    if not wait_for(device_found, 20):
        raise RuntimeError("Не удалось найти устройство")

    device.set_on_connection_status_changed(on_connection)
    device.set_on_eeg(on_eeg)
    device.set_on_psd(on_psd)

    try:
        device.connect(bipolarChannels=BIPOLAR_CHANNELS)
        if not wait_for(device_connected, 40):
            raise RuntimeError("Не удалось подключиться")

        prepare_eeg_buffers()
        recording_started_at = time.monotonic()
        device.start()

        try:
            _figure, _animation = make_interface()
            plt.show()
        finally:
            device.stop()
    finally:
        if device_connected.is_set():
            device.disconnect()
        device.release()


if __name__ == "__main__":
    try:
        main()
    finally:
        if car is not None:
            car.close()
