"""Проверка выбора направления без Neiry и ESP32."""
import ast
from pathlib import Path
import unittest

source = Path(__file__).with_name("alpha_directions.py").read_text()
tree = ast.parse(source)
selector = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DirectionSelector")
namespace = {
    "DIRECTIONS": (("F", "ВПЕРЁД"), ("L", "ВЛЕВО"), ("R", "ВПРАВО"), ("B", "НАЗАД")),
    "SLOT_SECONDS": 4, "HOLD_SECONDS": 1.5, "RELEASE_SECONDS": 2,
}
exec(compile(ast.Module(body=[selector], type_ignores=[]), "selector", "exec"), namespace)
DirectionSelector = namespace["DirectionSelector"]


class SelectionTest(unittest.TestCase):
    def test_release_hold_and_rearm(self):
        s = DirectionSelector(0)
        self.assertIsNone(s.update(0, True))
        s.update(1, False)
        s.update(3, False)
        self.assertIsNone(s.update(7.5, True))
        self.assertEqual(s.update(9.1, True), "L")
        self.assertIsNone(s.update(11, True))
        s.update(12, False)
        s.update(14, False)
        s.update(22.5, True)
        self.assertEqual(s.update(24.1, True), "R")

    def test_short_activation_does_not_select(self):
        s = DirectionSelector(0)
        s.update(0, False)
        s.update(2, False)
        s.update(3, True)
        self.assertIsNone(s.update(4, False))
        self.assertIsNone(s.update(4.5, True))
        self.assertEqual(s.update(6.1, True), "F")


if __name__ == "__main__":
    unittest.main()
