import threading
import unittest

from gyro_directions import GyroClassifier, eeg
from gyro_car_link import CarLink
from unittest.mock import patch


class ControlTest(unittest.TestCase):
    def test_repeated_discovery_does_not_create_device(self):
        previous = eeg.device
        eeg.device_found.set()
        try:
            with patch.object(eeg, "Device", side_effect=AssertionError("duplicate device")):
                eeg.on_devices(None, [object()], None)
            self.assertIs(eeg.device, previous)
        finally:
            eeg.device_found.clear()

    def test_turn_requires_sustained_movement(self):
        c = GyroClassifier()
        c.start, c.axis, c.center, c.left_sign, c.threshold = 0, 0, [0, 0, 0], 1, 2
        c.update(20, (1, 0, 0))
        self.assertEqual(c.direction, "ПРЯМО")
        c.update(21, (3, 0, 0))
        self.assertEqual(c.direction, "ПРЯМО")
        c.update(21.3, (3, 0, 0))
        self.assertEqual(c.direction, "ВЛЕВО")
        c.update(21.4, (0, 0, 0))
        self.assertEqual(c.direction, "ПРЯМО")
        c.update(22, (-3, 0, 0))
        c.update(22.3, (-3, 0, 0))
        self.assertEqual(c.direction, "ВПРАВО")

    def test_signal_loss_resets_automatic_delay(self):
        car = CarLink.__new__(CarLink)
        car.lock = threading.Lock()
        car.ready = False
        car.ready_since = None
        with patch("gyro_car_link.time.monotonic", return_value=10):
            car.set_command("F", True)
        self.assertEqual(car.ready_since, 10)
        with patch("gyro_car_link.time.monotonic", return_value=12):
            car.set_command("F", True)
        self.assertEqual(car.ready_since, 10)
        car.set_command("F", False)
        self.assertIsNone(car.ready_since)
        self.assertEqual(car.command, "S")
        with patch("gyro_car_link.time.monotonic", return_value=20):
            car.set_command("B", True)
        self.assertEqual(car.ready_since, 20)


if __name__ == "__main__":
    unittest.main()
