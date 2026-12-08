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
from lesson_3.mi_steering import (
    SteeringSettings, longitudinal_direction, steering_command, turn_direction,
)
from lesson_3.singlem_turns import CHANNELS, WINDOW_SECONDS, SingLEMTurns, TrialRecorder


DEVICE_TYPE = DeviceType.Band
BIPOLAR_CHANNELS = False
TARGET_SERIAL = "822496"
EEG_SECONDS = 5
PSD_MAX_HZ = 40
ALPHA_LOW_HZ = 8
ALPHA_HIGH_HZ = 13
ALPHA_HISTORY_SECONDS = 20
STEERING = SteeringSettings(reverse_below=None, forward_at=1e-10)
SIGNAL_TIMEOUT = 2.0
TURN_UPDATE_SECONDS = 0.5
TURN_SIGNAL_TIMEOUT = 0.75
PROGRESS_STEP_UP = 2
PROGRESS_STEP_DOWN = 1
UPDATE_MS = 100

locator = None
device = None
channel_names = []
eeg_buffers = []
turn_model = None
recorder = None
turn_buffers = []
turn_channel_indices = []
last_eeg_at = None
turn_status = "SingLEM выключен"
sample_rate = 250.0
psd_frequencies = np.array([])
psd_values = []
alpha_times = deque()
alpha_values = deque()
progress = 0.0
recording_started_at = 0.0
device_found = threading.Event()
device_connected = threading.Event()


def on_devices(current_locator, devices, fail_reason):
    global device

    if device_found.is_set():
        return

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
    global last_eeg_at

    sample_count = eeg.get_samples_count()
    if not sample_count:
        return
    now = time.monotonic()
    if last_eeg_at is not None and now - last_eeg_at > TURN_SIGNAL_TIMEOUT:
        for buffer in turn_buffers:
            buffer.clear()
    channel_count = min(eeg.get_channels_count(), len(eeg_buffers))
    if turn_channel_indices and max(turn_channel_indices) >= channel_count:
        for buffer in turn_buffers:
            buffer.clear()

    last_eeg_at = now
    for sample_index in range(sample_count):
        for channel_index in range(channel_count):
            value = eeg.get_processed_value(channel_index, sample_index)
            eeg_buffers[channel_index].append(value)
        for index, buffer in zip(turn_channel_indices, turn_buffers):
            if index < channel_count:
                buffer.append(eeg_buffers[index][-1])


def calculate_alpha_power(frequencies, spectra):
    alpha_mask = (
        (frequencies >= ALPHA_LOW_HZ)
        & (frequencies <= ALPHA_HIGH_HZ)
    )

    if not spectra or np.count_nonzero(alpha_mask) < 2:
        return float("nan")

    channel_powers = [
        np.trapezoid(spectrum[alpha_mask], frequencies[alpha_mask])
        for spectrum in spectra
    ]
    return float(np.mean(channel_powers))


def on_psd(_device, psd):
    global psd_frequencies, psd_values, progress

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

    alpha_power = calculate_alpha_power(psd_frequencies, psd_values)
    elapsed = time.monotonic() - recording_started_at
    alpha_times.append(elapsed)
    alpha_values.append(alpha_power)

    while alpha_times and elapsed - alpha_times[0] > ALPHA_HISTORY_SECONDS:
        alpha_times.popleft()
        alpha_values.popleft()

    if longitudinal_direction(alpha_power, STEERING) == "F":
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
    global channel_names, eeg_buffers, sample_rate, turn_channel_indices, turn_buffers

    channels = device.get_channel_names()
    channel_names = [
        channels.get_name_by_index(index)
        for index in range(len(channels))
    ]
    sample_rate = device.get_eeg_sample_rate()
    buffer_size = int(sample_rate * EEG_SECONDS)
    eeg_buffers = [deque(maxlen=buffer_size) for _ in channel_names]
    if (turn_model is not None or recorder is not None) and all(name in channel_names for name in CHANNELS):
        turn_channel_indices = [channel_names.index(name) for name in CHANNELS]
        turn_buffers = [deque(maxlen=WINDOW_SECONDS * int(sample_rate)) for _ in CHANNELS]

    print("Частота дискретизации:", sample_rate, "Гц")
    print("Каналы:", ", ".join(channel_names))
    print(f"Порог движения вперёд: {STEERING.forward_at:.2e} В²")
    if STEERING.reverse_below is not None:
        print(f"Порог движения назад: {STEERING.reverse_below:.2e} В²")


def current_alpha(now):
    if device_connected.is_set() and alpha_times and now - recording_started_at - alpha_times[-1] < SIGNAL_TIMEOUT:
        alpha = alpha_values[-1]
        if np.isfinite(alpha) and alpha >= 0:
            return alpha
    return None


def make_interface():
    ink, muted, paper, rule = "#e1edf1", "#a9becb", "#192a38", "#405463"
    blue, teal, deck = "#8cc7ff", "#72d7c5", "#203a42"
    channel_colors = (blue, "#f3bd85", "#c4aff5", teal)
    figure = plt.figure(figsize=(12, 8.4), facecolor=paper, layout="constrained")
    figure.canvas.manager.set_window_title("Neiry · Монитор движения")
    figure.suptitle(f"Монитор движения   /   Neiry {TARGET_SERIAL}", color=ink, fontsize=19, x=0.025, ha="left")
    grid = figure.add_gridspec(3, 2, height_ratios=(2.2, 1.6, 1.05), width_ratios=(2.2, 1))
    alpha_axis = figure.add_subplot(grid[0, 0])
    eeg_axis = figure.add_subplot(grid[1, 0])
    psd_axis = figure.add_subplot(grid[1:, 1])
    progress_axis = figure.add_subplot(grid[2, 0])
    status_axis = figure.add_subplot(grid[0, 1], facecolor=deck)
    status_axis.set_xticks([])
    status_axis.set_yticks([])
    for spine in status_axis.spines.values():
        spine.set_visible(False)

    for axis in (eeg_axis, psd_axis, alpha_axis, progress_axis):
        axis.set_facecolor(paper)
        axis.tick_params(colors=muted, labelsize=9)
        axis.xaxis.label.set_color(muted)
        axis.yaxis.label.set_color(muted)
        axis.yaxis.get_offset_text().set_color(muted)
        axis.grid(color=rule, alpha=0.55)
        axis.set_axisbelow(True)
        for name, spine in axis.spines.items():
            spine.set_visible(name in ("bottom", "left"))
            spine.set_color(rule)

    eeg_lines = [eeg_axis.plot([], [], color=color, label=name)[0] for name, color in zip(channel_names, channel_colors)]
    psd_lines = [psd_axis.plot([], [], color=color, label=name)[0] for name, color in zip(channel_names, channel_colors)]

    eeg_axis.set_title("ЭЭГ", loc="left", color=ink)
    eeg_axis.set(xlabel="Время, с", ylabel="Амплитуда, В", xlim=(-EEG_SECONDS, 0))
    eeg_axis.legend(loc="upper left", ncols=4, facecolor=paper, edgecolor=rule, labelcolor=ink, fontsize=9)

    psd_axis.set_title("Спектр сигнала", loc="left", color=ink)
    psd_axis.set(xlabel="Частота, Гц", ylabel="PSD, В²/Гц", xlim=(0, PSD_MAX_HZ), yscale="log", ylim=(1e-15, 1e-6))
    psd_axis.axvspan(ALPHA_LOW_HZ, ALPHA_HIGH_HZ, color=blue, alpha=0.13)

    alpha_axis.set_title("Альфа-мощность", loc="left", color=ink)
    alpha_axis.set(xlabel="Время, с", ylabel="Мощность, В²", xlim=(-ALPHA_HISTORY_SECONDS, 0))
    # Keep the command boundaries readable when a movement artifact is much larger.
    back_limit = STEERING.reverse_below
    alpha_axis.set_yscale("symlog", linthresh=max((back_limit or STEERING.forward_at) * 2, 1e-12))
    alpha_axis.set_ylim(0, STEERING.forward_at * 2)
    forward_label = "Назад / вперёд"
    if back_limit is not None:
        alpha_axis.axhspan(back_limit, STEERING.forward_at, color=blue, alpha=0.21)
        alpha_axis.axhline(back_limit, color=blue, linestyle=":", label="Назад / стоп")
        forward_label = "Стоп / вперёд"
    alpha_axis.axhline(STEERING.forward_at, color=blue, linestyle="--", label=forward_label)
    alpha_axis.legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=9)
    alpha_line, = alpha_axis.plot([], [], color=teal, linewidth=2)

    progress_axis.set_title("Прогресс", loc="left", color=ink)
    progress_axis.set(xlim=(0, 100), ylim=(-0.4, 0.4), yticks=[])
    progress_axis.barh(0, 100, color=rule, height=0.45)
    progress_bar = progress_axis.barh(0, 0, color=blue, height=0.45)[0]
    progress_text = progress_axis.text(
        50, 0, "0 %", ha="center", va="center", color=ink,
        bbox={"facecolor": paper, "edgecolor": "none", "pad": 3},
    )

    status_axis.text(0.07, 0.88, "Движение по альфа-мощности", color=muted, transform=status_axis.transAxes)
    direction_text = status_axis.text(0.07, 0.74, "Ждём ЭЭГ", color=ink, fontsize=17, weight="bold", transform=status_axis.transAxes)
    power_text = status_axis.text(0.07, 0.59, "—", color=teal, fontsize=12, transform=status_axis.transAxes)
    thresholds = f"Вперёд выше {STEERING.forward_at:.1e} В²"
    if back_limit is not None:
        thresholds += f" · назад ниже {back_limit:.1e} В²"
    else:
        thresholds += " · иначе назад"
    status_axis.text(0.07, 0.48, thresholds, color=muted, fontsize=8, transform=status_axis.transAxes)
    turn_text = status_axis.text(0.07, 0.34, turn_status, color=ink, fontsize=10, transform=status_axis.transAxes)
    scores_text = status_axis.text(0.07, 0.20, "", color=muted, fontsize=9, transform=status_axis.transAxes)
    command_text = status_axis.text(0.07, 0.07, "", color=teal, fontsize=9, transform=status_axis.transAxes)
    if recorder is not None:
        figure.canvas.mpl_connect("key_press_event", lambda event: recorder.request(event.key, time.monotonic()))
    last_turn_at = float("-inf")
    scores = None

    def update(_frame):
        nonlocal last_turn_at, scores
        locator.update()

        for line, buffer in zip(eeg_lines, eeg_buffers):
            values = np.asarray(buffer)
            times = np.arange(-len(values), 0) / sample_rate
            line.set_data(times, values)

        eeg_axis.relim()
        eeg_axis.autoscale_view(scalex=False, scaley=True)

        for line, values in zip(psd_lines, psd_values):
            line.set_data(psd_frequencies, np.maximum(values, np.finfo(float).tiny))

        now = time.monotonic()
        if alpha_values:
            times = np.asarray(alpha_times) - (now - recording_started_at)
            values = np.asarray(alpha_values)
            alpha_line.set_data(times, values)
            valid = values[np.isfinite(values)]
            upper = max(valid.max(initial=0) * 1.1, STEERING.forward_at * 2)
            alpha_axis.set_ylim(0, upper)

        alpha = current_alpha(now)
        direction = "S" if alpha is None else longitudinal_direction(alpha, STEERING)
        if alpha is None:
            direction_text.set_text("Нет свежей ЭЭГ" if alpha_times else "Ждём ЭЭГ")
            power_text.set_text("—")
        else:
            direction_text.set_text({"F": "Вперёд", "B": "Назад", "S": "Стоп"}[direction])
            power_text.set_text(f"{alpha:.3e} В²")

        if turn_model is not None:
            waiting = not turn_buffers or any(len(buffer) < buffer.maxlen for buffer in turn_buffers)
            eeg_fresh = device_connected.is_set() and last_eeg_at is not None and now - last_eeg_at < TURN_SIGNAL_TIMEOUT
            if not eeg_fresh or waiting:
                scores = None
                turn_text.set_text("SingLEM · ждём 3 с ЭЭГ" if turn_buffers else "SingLEM · нужны O1, T3, T4, O2")
            elif now - last_turn_at >= TURN_UPDATE_SECONDS:
                scores = turn_model.predict(np.array(turn_buffers), int(sample_rate))
                last_turn_at = now
                if scores is None:
                    turn_text.set_text("SingLEM · помеха в сигнале")
                else:
                    turn = turn_direction(scores, STEERING)
                    turn_text.set_text("SingLEM · " + {"L": "влево", "R": "вправо", "": "без поворота"}[turn])

            if scores is not None:
                left, right, rest = scores
                scores_text.set_text(f"Лево {left:.2f}   Право {right:.2f}   Покой {rest:.2f}")
                command = steering_command(
                    alpha if alpha is not None else 0.0,
                    left_score=left, right_score=right, rest_score=rest,
                    signal_fresh=alpha is not None, settings=STEERING,
                )
            else:
                scores_text.set_text("")
                command = "S"
            command_text.set_text(f"Команда {command} · предпросмотр")

        if recorder is not None:
            message = recorder.update(now, int(sample_rate), turn_buffers, last_eeg_at)
            command_text.set_text(message)

        progress_bar.set_color(teal if direction == "F" else blue)
        progress_bar.set_width(progress if alpha is not None else 0)
        progress_text.set_text(f"{progress:.0f} %" if alpha is not None else "—")
        return eeg_lines + psd_lines + [
            alpha_line, direction_text, power_text, progress_bar, progress_text,
            turn_text, scores_text, command_text,
        ]

    animation = FuncAnimation(
        figure,
        update,
        interval=UPDATE_MS,
        blit=False,
        cache_frame_data=False,
    )
    return figure, animation


def main(with_turn_model=False, record_mi=False):
    global locator, recording_started_at, turn_model, turn_status, recorder

    if record_mi:
        recorder = TrialRecorder()
        print(f"Записанные пробы будут сохранены в {recorder.directory}")

    if with_turn_model:
        try:
            turn_model = SingLEMTurns()
            turn_status = "SingLEM · ждём ЭЭГ"
            head = "дообученный SingLEM" if turn_model.finetuned else "настроенный под Neiry" if turn_model.personal else "базовый PhysioNet"
            print(f"SingLEM загружен, классификатор {head}")
        except (FileNotFoundError, ImportError, ValueError, RuntimeError) as error:
            turn_status = "SingLEM недоступен"
            print(f"{turn_status}: {error}")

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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--record-mi", action="store_true", help="Записать размеченные пробы по клавишам 1, 2, 3")
    options = parser.parse_args()
    main(with_turn_model=True, record_mi=options.record_mi)
