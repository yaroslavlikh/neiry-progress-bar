"""Combine alpha power and motor imagery scores into an ESP32 command."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SteeringSettings:
    reverse_below: float | None = 1e-11
    forward_at: float = 1.2e-11
    turn_confidence: float = 0.65
    turn_margin: float = 0.15
    duty_percent: int = 30

    def __post_init__(self):
        if not 0 < self.forward_at < float("inf"):
            raise ValueError("Forward threshold must be positive and finite")
        if self.reverse_below is not None and not 0 <= self.reverse_below < self.forward_at:
            raise ValueError("Reverse threshold must be below the forward threshold")
        if not 0 < self.turn_confidence <= 1 or not 0 < self.turn_margin <= 1:
            raise ValueError("Turn thresholds must be in (0, 1]")
        if type(self.duty_percent) is not int or not 1 <= self.duty_percent <= 100:
            raise ValueError("Duty must be an integer from 1 to 100")


def longitudinal_direction(alpha_power: float, settings: SteeringSettings) -> str:
    """Return F, B or S from alpha power in V². None removes the stop band."""
    if not isfinite(alpha_power) or alpha_power < 0:
        return "S"
    if alpha_power > settings.forward_at:
        return "F"
    if settings.reverse_below is None or alpha_power < settings.reverse_below:
        return "B"
    return "S"


def steering_command(
    alpha_power: float,
    *,
    left_score: float,
    right_score: float,
    rest_score: float,
    signal_fresh: bool,
    settings: SteeringSettings = SteeringSettings(),
) -> str:
    """Return a car command using alpha power in V² and class scores in [0, 1]."""
    if not signal_fresh:
        return "S"

    direction = longitudinal_direction(alpha_power, settings)
    if direction == "S":
        return "S"

    scores = (left_score, right_score, rest_score)
    if not all(0 <= score <= 1 for score in scores):
        return "S"

    return f"{direction}{turn_direction(scores, settings)},{settings.duty_percent}"


def turn_direction(scores, settings: SteeringSettings) -> str:
    """Return L, R or an empty string when the model does not request a turn."""
    left, right, rest = scores
    if left >= settings.turn_confidence and left - max(right, rest) >= settings.turn_margin:
        return "L"
    if right >= settings.turn_confidence and right - max(left, rest) >= settings.turn_margin:
        return "R"
    return ""


if __name__ == "__main__":
    left = dict(left_score=0.8, right_score=0.1, rest_score=0.1)
    right = dict(left_score=0.1, right_score=0.8, rest_score=0.1)
    rest = dict(left_score=0.1, right_score=0.1, rest_score=0.8)
    for alpha, expected in (
        (0.9e-11, ("BL,30", "BR,30", "B,30")),
        (1e-11, ("S", "S", "S")),
        (1.2e-11, ("S", "S", "S")),
        (1.3e-11, ("FL,30", "FR,30", "F,30")),
    ):
        assert tuple(
            steering_command(alpha, signal_fresh=True, **scores)
            for scores in (left, right, rest)
        ) == expected
    assert steering_command(1.3e-11, signal_fresh=False, **left) == "S"
    assert steering_command(float("nan"), signal_fresh=True, **left) == "S"
    assert steering_command(
        1.3e-11, signal_fresh=True, left_score=0.65, right_score=0.04, rest_score=0.31,
        settings=SteeringSettings(turn_margin=0.4, duty_percent=20),
    ) == "F,20"
    binary_drive = SteeringSettings(reverse_below=None, forward_at=1e-10)
    assert steering_command(7e-11, signal_fresh=True, settings=binary_drive, **right) == "BR,30"
    assert steering_command(1e-10, signal_fresh=True, settings=binary_drive, **rest) == "B,30"
    assert steering_command(1.01e-10, signal_fresh=True, settings=binary_drive, **right) == "FR,30"
    assert steering_command(7e-11, signal_fresh=False, settings=binary_drive, **right) == "S"
    print("Steering checks passed")
