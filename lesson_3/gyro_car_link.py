"""BLE control for the explicitly versioned gyro car firmware."""
import asyncio
import threading
import time

from bleak import BleakClient, BleakScanner

NAME = "neuro_car_black"
RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
SPEED = 30
START_DELAY = 5.0


class CarLink:
    def __init__(self):
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.ready_since = None
        self.command = "S"
        self.ready = False
        self.updated = 0.0
        self.status = "Поиск машинки"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            asyncio.run(self._connect())
        except Exception as error:
            with self.lock:
                self.ready_since = None
                self.status = f"Машинка: ошибка ({error})"
            print(self.status, flush=True)

    async def _connect(self):
        print(f"Ищем машинку {NAME!r}...", flush=True)
        devices = await BleakScanner.discover(timeout=5)
        matches = [device for device in devices if device.name == NAME]
        if len(matches) != 1:
            raise RuntimeError(f"найдено устройств {NAME}: {len(matches)}")
        async with BleakClient(matches[0], timeout=10) as client:
            await client.write_gatt_char(RX, b"CAPS?", response=True)
            await asyncio.sleep(0.2)
            version = bytes(await client.read_gatt_char(TX)).decode().strip()
            if version != "GYROCAR2":
                raise RuntimeError("нужна прошивка gyro_car_firmware.py")
            print("Машинка подключена, прошивка проверена", flush=True)
            with self.lock:
                self.status = "Машинка подключена"
                self.ready_since = time.monotonic() if self.ready else None
            try:
                while not self.stopped.is_set() and client.is_connected:
                    with self.lock:
                        now = time.monotonic()
                        if now - self.updated > 0.7:
                            self.ready = False
                            self.ready_since = None
                        active = self.ready_since is not None and now - self.ready_since >= START_DELAY
                        command = self.command if active else "S"
                    data = "S" if command == "S" else f"{command},{SPEED}"
                    await asyncio.wait_for(client.write_gatt_char(RX, data.encode(), response=True), 0.8)
                    await asyncio.sleep(0.2)
            finally:
                with self.lock:
                    self.ready_since = None
                if client.is_connected:
                    await asyncio.wait_for(client.write_gatt_char(RX, b"S", response=True), 0.8)
        with self.lock:
            self.status = "Машинка отключена"
            self.ready_since = None

    def set_command(self, command, fresh):
        with self.lock:
            now = time.monotonic()
            self.updated = now
            if fresh and not self.ready:
                self.ready_since = now
            elif not fresh:
                self.ready_since = None
            self.ready = fresh
            self.command = command if fresh else "S"

    def label(self):
        with self.lock:
            if self.ready_since is None:
                state = "ожидание сигналов"
            elif time.monotonic() - self.ready_since < START_DELAY:
                state = "подготовка к движению"
            else:
                state = "управление по сигналам"
            return self.status + " | " + state

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=3)
