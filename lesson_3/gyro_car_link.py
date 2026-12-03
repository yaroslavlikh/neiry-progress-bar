"""BLE control for the explicitly versioned gyro car firmware."""
import asyncio
import threading
import time

from bleak import BleakClient, BleakScanner

NAME = "neuro_car_black"
RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
SPEED = 30


class CarLink:
    def __init__(self):
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.armed = False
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
                self.armed = False
                self.status = f"Машинка: ошибка ({error})"

    async def _connect(self):
        devices = await BleakScanner.discover(timeout=5)
        matches = [device for device in devices if device.name == NAME]
        if len(matches) != 1:
            raise RuntimeError(f"найдено устройств {NAME}: {len(matches)}")
        async with BleakClient(matches[0], timeout=10) as client:
            await client.write_gatt_char(RX, b"CAPS?", response=True)
            await asyncio.sleep(0.2)
            version = bytes(await client.read_gatt_char(TX)).decode().strip()
            if version != "GYROCAR1":
                raise RuntimeError("нужна прошивка gyro_car_firmware.py")
            with self.lock:
                self.status = "Машинка готова: ПРОБЕЛ — включить/остановить"
            try:
                while not self.stopped.is_set() and client.is_connected:
                    with self.lock:
                        if time.monotonic() - self.updated > 0.7:
                            self.armed = False
                        command = self.command if self.armed else "S"
                    data = "S" if command == "S" else f"{command},{SPEED}"
                    await asyncio.wait_for(client.write_gatt_char(RX, data.encode(), response=True), 0.8)
                    await asyncio.sleep(0.2)
            finally:
                with self.lock:
                    self.armed = False
                if client.is_connected:
                    await asyncio.wait_for(client.write_gatt_char(RX, b"S", response=True), 0.8)
        with self.lock:
            self.status = "Машинка отключена"
            self.armed = False

    def set_command(self, command, fresh):
        with self.lock:
            self.updated = time.monotonic()
            self.ready = fresh
            self.command = command if fresh else "S"
            if not fresh:
                self.armed = False

    def toggle(self):
        with self.lock:
            if self.status.startswith("Машинка готова") and self.ready and time.monotonic() - self.updated < 0.7:
                self.armed = not self.armed

    def label(self):
        with self.lock:
            return self.status + (" | движение включено" if self.armed else " | остановлено")

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=3)
