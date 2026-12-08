"""app.generation: the order and the error policy of one checked generation."""

from PIL import Image

import weather_gen as wg
from app.generation import generate_and_check
from verify.labels import GTBox
from verify.source import SourceLook, describe_source


class Checker:
    """Describes every photo as a rainy night and records the check calls."""

    def __init__(self):
        self.checked = []

    def describe_source(self, original):
        return SourceLook("night", "rainy", "clip")

    def check(self, original, generated, weather, labels=()):
        self.checked.append((weather, list(labels)))
        return {"decision": "pass"}


class CrashingCheck(Checker):
    def check(self, original, generated, weather, labels=()):
        raise RuntimeError("detector crashed")


class CrashingDescription(Checker):
    def describe_source(self, original):
        raise ValueError("bad tensor")


def photo():
    return Image.new("RGB", (160, 90), (120, 130, 140))


def run(checker, *, weather=None, auto_source=False, verify=True, labels=()):
    return generate_and_check(
        photo(),
        weather or wg.Weather(precipitation=60),
        auto_source=auto_source,
        use_diffusion=False,
        labels=list(labels),
        verify=verify,
        models=wg.Models.offline("disabled in tests"),
        checker=checker,
    )


def test_checks_the_generated_image_with_the_labels():
    checker = Checker()
    labels = [GTBox((10, 10, 50, 40), "car"), GTBox((60, 20, 80, 60), None)]
    result = run(checker, labels=labels)
    assert result.image.size == (160, 90)
    assert result.verification == {"decision": "pass"}
    assert result.verification_error is None
    assert checker.checked[0][1] == labels


def test_a_crashing_check_keeps_the_image():
    result = run(CrashingCheck())
    assert result.image.size == (160, 90)
    assert result.verification is None
    assert result.verification_error == "check failed: RuntimeError: detector crashed"


def test_a_crashing_description_falls_back_to_brightness():
    result = run(CrashingDescription(), auto_source=True)
    expected = describe_source(photo(), None)
    assert result.source["method"] == "brightness"
    assert result.source["timeofday"] == expected.timeofday
    assert result.source["used_timeofday"] == expected.timeofday
    assert result.source["error"] == "description failed: ValueError: bad tensor"
    assert result.verification == {"decision": "pass"}


def test_auto_uses_the_detected_time_of_day():
    checker = Checker()
    result = run(checker, auto_source=True)
    assert result.source["used_timeofday"] == "night"
    assert checker.checked[0][0].source_timeofday == "night"


def test_a_chosen_time_of_day_wins_over_the_detection():
    result = run(Checker(), weather=wg.Weather(precipitation=60, source_timeofday="daytime"))
    assert result.source["timeofday"] == "night"
    assert result.source["used_timeofday"] == "daytime"


def test_no_description_and_no_check_when_neither_is_asked_for():
    checker = Checker()
    result = run(checker, verify=False)
    assert result.source is None
    assert result.verification is None
    assert result.verification_error == "not requested (verify=false)"
    assert checker.checked == []
