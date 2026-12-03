import threading
import time
import unittest

from gyro_directions import GyroClassifier
from gyro_car_link import CarLink


class ControlTest(unittest.TestCase):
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

    def test_no_arm_without_fresh_signals(self):
        car = CarLink.__new__(CarLink)
        car.lock = threading.Lock()
        car.armed = False
        car.status = "Машинка готова"
        car.set_command("F", False)
        car.toggle()
        self.assertFalse(car.armed)
        car.set_command("F", True)
        car.toggle()
        self.assertTrue(car.armed)
        car.set_command("F", False)
        self.assertFalse(car.armed)
        self.assertEqual(car.command, "S")


if __name__ == "__main__":
    unittest.main()
