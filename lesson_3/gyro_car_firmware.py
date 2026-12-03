# main.py for ESP32 car (MicroPython)
# BLE Nordic UART control:
#   F,<pct> - forward
#   B,<pct> - backward
#   S       - stop
#   T/ping  - connection check
#
# Upload this file to ESP32 as main.py together with MX1508.py.

import asyncio
import bluetooth
import time

import aioble

from MX1508 import MX1508


# Nordic UART Service (NUS)
_UART_SERVICE_UUID = bluetooth.UUID("6E400001-B5A3-F393-E0A9-E50E24DCCA9E")
_UART_RX_CHAR_UUID = bluetooth.UUID("6E400002-B5A3-F393-E0A9-E50E24DCCA9E")
_UART_TX_CHAR_UUID = bluetooth.UUID("6E400003-B5A3-F393-E0A9-E50E24DCCA9E")

BLE_DEVICE_NAME = "neuro_car_black"
WATCHDOG_TIMEOUT_MS = 1000  # Stop unless commands arrive continuously

# Motor pins: MX1508(IN1, IN2)
motor_L = MX1508(4, 2)
motor_R = MX1508(18, 19)

uart_service = aioble.Service(_UART_SERVICE_UUID)
rx_characteristic = aioble.Characteristic(
    uart_service,
    _UART_RX_CHAR_UUID,
    write=True,
    capture=True,
)
tx_characteristic = aioble.Characteristic(
    uart_service,
    _UART_TX_CHAR_UUID,
    read=True,
    notify=True,
)
aioble.register_services(uart_service)

last_command_time = time.ticks_ms()


def pct_to_duty(percent):
    percent = max(0, min(100, int(percent)))
    return int(1023 * percent / 100)


def stop():
    motor_L.stop()
    motor_R.stop()


def forward_pct(percent):
    duty = pct_to_duty(percent)
    motor_L.forward(duty)
    motor_R.forward(duty)


def backward_pct(percent):
    duty = pct_to_duty(percent)
    motor_L.reverse(duty)
    motor_R.reverse(duty)


def turn_pct(direction, percent):
    duty = pct_to_duty(percent)
    slow = duty * 40 // 100
    backwards = direction[0] == "B"
    left_turn = direction[1] == "L"
    # При движении назад геометрия поворота зеркальна.
    left_duty, right_duty = (slow, duty) if left_turn != backwards else (duty, slow)
    if backwards:
        motor_L.reverse(left_duty)
        motor_R.reverse(right_duty)
    else:
        motor_L.forward(left_duty)
        motor_R.forward(right_duty)


def parse_command(raw):
    msg = raw.strip()
    if not msg:
        return None, None

    # Compatibility with old "AA516" / "AA615" airship-style commands.
    if len(msg) >= 5 and msg[:2].isalpha() and msg[2:5].isdigit():
        msg = msg[2:]

    # Numeric legacy commands from the airship controller.
    if msg.startswith("516"):
        return "F", _parse_optional_speed(msg, default=70)
    if msg.startswith("615"):
        return "B", _parse_optional_speed(msg, default=60)
    if msg.startswith("507") or msg.startswith("606") or msg.startswith("705") or msg.startswith("804"):
        return "S", None

    cmd = msg.split(",", 1)[0].upper()
    speed_pct = None
    if "," in msg:
        try:
            speed_pct = int(msg.split(",", 1)[1])
        except ValueError:
            speed_pct = None

    return cmd, speed_pct


def _parse_optional_speed(msg, default):
    if "," not in msg:
        return default
    try:
        return int(msg.split(",", 1)[1])
    except ValueError:
        return default


async def send_text(data):
    tx_characteristic.write(data.encode("utf-8"))


async def watchdog_loop(connection):
    while connection.is_connected():
        if time.ticks_diff(time.ticks_ms(), last_command_time) > WATCHDOG_TIMEOUT_MS:
            stop()
        await asyncio.sleep_ms(200)


async def handle_connection(connection):
    global last_command_time

    print("New BLE connection:", connection.device)
    stop()
    last_command_time = time.ticks_ms()
    watchdog_task = asyncio.create_task(watchdog_loop(connection))

    while connection.is_connected():
        try:
            _conn, data = await rx_characteristic.written()
        except Exception as exc:
            print("Receive error:", exc)
            break

        last_command_time = time.ticks_ms()
        msg = data.decode("utf-8").strip()
        print("Command:", msg)

        cmd, speed_pct = parse_command(msg)

        if msg == "CAPS?":
            stop()
            await send_text("GYROCAR2")
        elif cmd == "F":
            forward_pct(speed_pct if speed_pct is not None else 70)
            await send_text("ACK\n")
        elif cmd == "B":
            backward_pct(speed_pct if speed_pct is not None else 60)
            await send_text("ACK\n")
        elif cmd in ("FL", "FR", "BL", "BR"):
            turn_pct(cmd, speed_pct if speed_pct is not None else 30)
            await send_text("ACK")
        elif cmd == "S":
            stop()
            await send_text("ACK\n")
        elif cmd == "T" or msg.lower() == "ping":
            await send_text("OK\n")

    stop()
    watchdog_task.cancel()
    print("BLE disconnected")


async def main():
    stop()
    print("BLE car server started. Waiting for commands...")

    while True:
        async with await aioble.advertise(
            250000,
            name=BLE_DEVICE_NAME,
            services=[_UART_SERVICE_UUID],
        ) as connection:
            await handle_connection(connection)


try:
    asyncio.run(main())
finally:
    stop()


