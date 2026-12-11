import csv
import json

import numpy as np
import pytest
from PIL import Image

import verify as vf
import weather_gen as wg
from verify.adapters import Detection
from verify.labels import GTBox, LabeledImage

ORIGINAL, GENERATED = 100, 50  # pixel value that tells the fake detector which image it sees


class FakeDetector:
    """Returns fixed detections per image, keyed by the image's top-left red value."""

    def __init__(self, by_image):
        self.by_image = by_image
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        return list(self.by_image.get(img.getpixel((0, 0))[0], ()))


class FakeJudge:
    def __init__(self, p):
        self.p = p

    def agreement(self, img, target_text, baseline_text):
        return self.p


def solid(value, size=(320, 180)):
    return Image.new("RGB", size, (value, value, value))


def det(box, label="car", score=0.9):
    return Detection(box, label, score)


def test_size_buckets_follow_coco():
    assert vf.size_bucket((0, 0, 31, 31)) == "small"
    assert vf.size_bucket((0, 0, 32, 32)) == "medium"
    assert vf.size_bucket((0, 0, 96, 96)) == "large"


def test_match_is_one_to_one_and_class_aware():
    gt = [(0, 0, 10, 10), (5, 0, 15, 10)]
    dets = [(5, 0, 15, 10), (0, 0, 10, 10), (0, 0, 10, 10)]
    pairs = vf.match(gt, ["car", "car"], dets, ["car", "car", "person"])
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 1), (1, 0)]
    assert vf.match(gt, ["car", "car"], dets, ["bus", "bus", "bus"]) == []
    assert vf.match([], [], dets, ["car"] * 3) == []


def test_fair_baseline_kept_rate_and_lost_sizes():
    gt = [
        GTBox((10, 10, 150, 120), "car"),  # large, found on the original, kept
        GTBox((200, 20, 220, 40), "car"),  # small, found on the original, lost
        GTBox((250, 50, 280, 120), "pedestrian"),  # missed by the detector on the original
        GTBox((5, 5, 20, 20), "traffic sign"),  # not a COCO class: not checkable
    ]
    detector = FakeDetector(
        {
            ORIGINAL: [det((12, 10, 150, 118)), det((200, 20, 221, 41))],
            GENERATED: [det((10, 12, 148, 120))],
        }
    )
    ver = vf.verify_pair(solid(ORIGINAL), solid(GENERATED), gt, detector=detector)
    assert (ver.gt_boxes, ver.checkable, ver.baseline, ver.kept) == (4, 3, 2, 1)
    assert ver.kept_rate == 0.5
    assert ver.large_lost == 0
    assert [(o.index, o.size, o.kept) for o in ver.objects] == [
        (0, "large", True),
        (1, "small", False),
    ]
    assert ver.decision == "reject"  # kept < 0.7
    assert ver.weather_ok is None  # no judge


def test_invented_ignores_unlabeled_objects_seen_on_the_original():
    gt = [GTBox((10, 10, 100, 100), "car")]
    detector = FakeDetector(
        {
            ORIGINAL: [det((10, 10, 100, 100)), det((150, 20, 250, 120), "truck")],
            GENERATED: [
                det((10, 10, 100, 100)),
                det((150, 20, 250, 120), "truck"),  # unlabeled in BDD but on the original
                det((260, 100, 310, 170), "bus"),  # new and confident: invented
                det((20, 120, 60, 170), "person", score=0.3),  # new but not confident
                det((200, 130, 230, 170), "potted plant"),  # not a checked class
            ],
        }
    )
    ver = vf.verify_pair(solid(ORIGINAL), solid(GENERATED), gt, detector=detector)
    assert ver.invented == 1
    assert ver.kept_rate == 1.0


def test_original_detections_are_reused():
    detector = FakeDetector({ORIGINAL: [det((10, 10, 100, 100))], GENERATED: []})
    cached = detector.detect(solid(ORIGINAL))
    vf.verify_pair(
        solid(ORIGINAL),
        solid(GENERATED),
        [GTBox((10, 10, 100, 100), "car")],
        detector=detector,
        original_detections=cached,
    )
    assert detector.calls == 2  # the cache call and the generated image only


@pytest.mark.parametrize(
    ("kept", "large_lost", "weather_ok", "decision"),
    [
        (0.95, 0, True, "pass"),
        (0.95, 1, True, "review"),  # a large object lost
        (0.95, 0, False, "review"),  # weather does not agree
        (0.95, 0, None, "review"),  # weather not checked
        (0.8, 0, True, "review"),
        (0.6, 0, True, "reject"),
        (None, 0, True, "review"),  # nothing the detector could check
    ],
)
def test_decision_rules(kept, large_lost, weather_ok, decision):
    assert vf.decide(kept, large_lost, weather_ok, vf.Rules()) == decision


def test_weather_check_and_pass():
    gt = [GTBox((10, 10, 100, 100), "car")]
    detector = FakeDetector(
        {ORIGINAL: [det((10, 10, 100, 100))], GENERATED: [det((11, 10, 100, 99))]}
    )
    ver = vf.verify_pair(
        solid(ORIGINAL),
        solid(GENERATED),
        gt,
        detector=detector,
        judge=FakeJudge(0.8),
        target_text="a photo of a street in heavy rain",
    )
    assert ver.weather_ok and ver.weather_agreement == 0.8
    assert ver.decision == "pass"
    assert ver.reasons == ()  # nothing to explain on a pass


def _two_cars(generated, judge=None, target="a photo of a street at night"):
    """Two labeled cars (one large, one medium), both found on the original."""
    gt = [GTBox((10, 10, 150, 120), "car"), GTBox((200, 20, 250, 60), "car")]
    detector = FakeDetector(
        {ORIGINAL: [det((10, 10, 150, 120)), det((200, 20, 250, 60))], GENERATED: generated}
    )
    return vf.verify_pair(
        solid(ORIGINAL), solid(GENERATED), gt, detector=detector, judge=judge, target_text=target
    )


def test_reasons_explain_reject_and_review():
    lost_large = _two_cars([det((200, 20, 250, 60))], FakeJudge(0.2))
    assert lost_large.decision == "reject"
    assert lost_large.reasons == (
        "1 of 2 labeled objects kept (0.50 < 0.70); 1 lost",
        "large car lost (box 0)",
        "does not look like 'a photo of a street at night' to CLIP (0.20 < 0.50)",
    )
    kept_all = _two_cars([det((10, 10, 150, 120)), det((200, 20, 250, 60))])
    assert kept_all.decision == "review"
    assert kept_all.reasons == ("weather not checked",)  # no judge
    no_change = _two_cars([det((10, 10, 150, 120))], FakeJudge(0.9), target=None)
    assert no_change.reasons == (
        "1 of 2 labeled objects kept (0.50 < 0.70); 1 lost",
        "weather not checked: no weather or time-of-day change to check",
    )
    assert [o.box for o in kept_all.objects] == [(10, 10, 150, 120), (200, 20, 250, 60)]


@pytest.mark.parametrize(
    ("other", "why"),
    [
        ("car", "5 not found on the original"),
        (
            "traffic sign",
            "5 cannot be checked by the detector",
        ),
    ],
)
def test_one_object_of_six_is_not_a_pass(other, why):
    box = (10, 10, 100, 100)
    gt = [GTBox(box, "car")] + [GTBox((150, 10 * k, 170, 10 * k + 9), other) for k in range(5)]
    ver = vf.verify_pair(
        solid(ORIGINAL),
        solid(GENERATED),
        gt,
        detector=FakeDetector({ORIGINAL: [det(box)], GENERATED: [det(box)]}),
        judge=FakeJudge(0.9),
        target_text="a photo of a street at night",
    )
    assert (ver.gt_boxes, ver.kept, ver.kept_rate) == (6, 1, 1.0)  # what was found is kept
    assert ver.decision == "review"
    assert ver.reasons == (f"only 1 of 6 labeled objects matched; {why}",)


def test_reasons_when_nothing_can_be_checked():
    signs = [GTBox((5, 5, 20, 20), "traffic sign")]
    ver = vf.verify_pair(solid(ORIGINAL), solid(GENERATED), signs, detector=FakeDetector({}))
    assert ver.decision == "review"
    assert ver.reasons[0].startswith("none of the 1 labeled objects can be checked")
    missed = [GTBox((10, 10, 100, 100), "car")]
    ver = vf.verify_pair(solid(ORIGINAL), solid(GENERATED), missed, detector=FakeDetector({}))
    assert ver.reasons[0].startswith("the detector found none of the 1 labeled objects")
    ver = vf.verify_pair(solid(ORIGINAL), solid(GENERATED), [], detector=FakeDetector({}))
    assert ver.reasons[0] == "no labeled objects to check"


@pytest.mark.parametrize(
    ("weather", "text"),
    [
        (wg.Weather(), None),  # clear day: looks like the baseline text itself
        (wg.Weather(cloudiness=35), None),  # too little weather to check
        (wg.Weather(sun_altitude_angle=-25), "a photo of a street at night"),
        (wg.Weather(precipitation=30), "a photo of a street in the rain"),
        (wg.Weather(fog_density=40, sun_altitude_angle=-5), "a photo of a street at dusk in fog"),
        (wg.Weather(wetness=80), "a photo of a wet street"),
        (wg.Weather(cloudiness=90), "a photo of a street under an overcast sky"),
        (wg.Weather(snow=80, sun_altitude_angle=-25), "a photo of a snowy street at night"),
    ],
)
def test_target_text(weather, text):
    assert vf.target_text(weather) == text


def test_condition_texts():
    assert {t: vf.condition(t).target_text for t in vf.CONDITION_TAGS} == {
        "night": "a photo of a street at night",
        "dusk": "a photo of a street at dusk",
        "rain": "a photo of a street in heavy rain",
        "fog": "a photo of a street in dense fog",
        "snow": "a photo of a snowy street",
    }


def test_verifier_uses_labels_or_the_original_detections():
    detector = FakeDetector(
        {
            ORIGINAL: [det((10, 10, 100, 100)), det((150, 20, 250, 120), "truck", score=0.3)],
            GENERATED: [det((10, 10, 100, 100))],
        }
    )
    verifier = vf.Verifier(detector, FakeJudge(0.9))
    night = wg.Weather(sun_altitude_angle=-25)
    by_labels = verifier.check(
        solid(ORIGINAL), solid(GENERATED), night, [GTBox((10, 10, 100, 100), "car")]
    )
    assert by_labels["label_source"] == "labels" and by_labels["decision"] == "pass"
    assert by_labels["target_text"] == "a photo of a street at night"
    # boxes without a category: the confident original detections are the reference
    by_detector = verifier.check(
        solid(ORIGINAL), solid(GENERATED), night, [GTBox((10, 10, 100, 100), None)]
    )
    assert by_detector["label_source"] == "detector"
    assert by_detector["baseline"] == 1  # the low-score truck is not a reference
    json.dumps(by_detector)  # JSON-ready


def test_verifier_remembers_a_failed_load():
    class Missing:
        calls = 0

        def detect(self, img):
            Missing.calls += 1
            raise ImportError("No module named 'ultralytics'")

    verifier = vf.Verifier(Missing())
    for _ in range(2):
        with pytest.raises(vf.VerifierUnavailable, match="ultralytics"):
            verifier.check(solid(ORIGINAL), solid(GENERATED), wg.Weather())
    assert Missing.calls == 1


def test_layout_ssim_is_one_for_identical_edges():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    assert vf.check.layout_ssim(img, img) == pytest.approx(1.0)
    assert vf.check.layout_ssim(img, solid(0, img.size)) < 0.5


def test_generated_size_must_match():
    with pytest.raises(ValueError, match="size"):
        vf.verify_pair(solid(1), solid(1, (10, 10)), [], detector=FakeDetector({}))


def test_load_labels_bdd_and_simple(tmp_path):
    bdd = [
        {
            "name": "a.jpg",
            "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [
                {"category": "car", "box2d": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}},
                {"category": "lane", "poly2d": []},
            ],
        },
        {"name": "b.jpg", "attributes": {"weather": "rainy", "timeofday": "night"}, "labels": []},
    ]
    (tmp_path / "bdd.json").write_text(json.dumps(bdd))
    images = vf.load_labels(tmp_path / "bdd.json")
    assert [(li.name, li.clear_day, len(li.boxes)) for li in images] == [
        ("a.jpg", True, 1),
        ("b.jpg", False, 0),
    ]
    assert images[0].boxes[0] == GTBox((1.0, 2.0, 30.0, 40.0), "car")

    simple = [{"file": "c.jpg", "boxes": [[1, 2, 3, 4]], "labels": ["truck"]}]
    (tmp_path / "simple.json").write_text(json.dumps(simple))
    (img,) = vf.load_labels(tmp_path / "simple.json")
    assert img.clear_day and img.boxes[0].coco_class == "truck"


def test_unknown_condition():
    with pytest.raises(ValueError, match="unknown condition"):
        vf.condition("hail")
    assert vf.condition("night").weather.sun_altitude_angle < -10


def test_run_batch_writes_images_meta_csvs_and_summary(tmp_path):
    rng = np.random.default_rng(1)
    src = tmp_path / "src.jpg"
    Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)).save(src)
    labeled = LabeledImage("src.jpg", (GTBox((10, 10, 120, 80), "car"),))
    detector = FakeDetector({})
    detector.detect = lambda img: [det((10, 10, 120, 80))]  # same car on every image
    out = tmp_path / "out"
    summary = vf.run_batch(
        [(src, labeled)],
        [vf.condition("fog"), vf.condition("night")],
        out,
        detector=detector,
        judge=FakeJudge(0.9),
        use_diffusion=False,
        models=wg.Models.offline("disabled in tests"),
        log=lambda msg: None,
    )
    assert (out / "src_fog.jpg").is_file() and (out / "src_night.jpg").is_file()
    record = json.loads((out / "src_fog.json").read_text())
    assert record["implementation"] == "E"  # the batch measures what the app ships
    assert record["preservation"]["detail_box_count"] == 1
    assert record["source"] == "src.jpg" and record["condition"] == "fog"
    assert record["verification"]["decision"] == "pass"
    assert record["verification"]["reasons"] == []
    with open(out / "results.csv", newline="") as f:
        assert [r["condition"] for r in csv.DictReader(f)] == ["fog", "night"]
    with open(out / "objects.csv", newline="") as f:
        assert [r["size"] for r in csv.DictReader(f)] == ["medium", "medium"]
    assert list(summary) == ["fog", "night", "all"]
    assert summary["all"]["pass"] == 2 and summary["all"]["kept_rate_by_size"]["medium"] == 1.0
    assert "| fog |" in (out / "summary.md").read_text()


class FixedClip:
    """Zero-shot stand-in: always picks the class at `pick[len(texts)]`."""

    def __init__(self, pick):
        self.pick = pick

    def classify(self, img, texts):
        k = self.pick[len(texts)]
        return [0.9 if i == k else 0.1 / (len(texts) - 1) for i in range(len(texts))]


def test_describe_source_picks_the_best_class():
    look = vf.describe_source(solid(200), FixedClip({3: 0, 5: 3}))
    assert (look.timeofday, look.weather, look.method) == ("daytime", "foggy", "clip")
    assert look.not_clear and look.to_dict()["not_clear"] is True


def test_describe_source_without_clip_uses_brightness():
    look = vf.describe_source(solid(5), None)
    assert (look.timeofday, look.weather, look.method) == ("night", None, "brightness")


def test_source_accuracy_against_bdd_attributes(tmp_path):
    from verify.source import evaluate

    paths = []
    for name in ("a", "b", "c"):
        solid(200).save(tmp_path / f"{name}.jpg")
        paths.append(tmp_path / f"{name}.jpg")
    items = [
        (paths[0], "clear", "daytime"),
        (paths[1], "partly cloudy", "night"),  # partly cloudy counts as clear
        (paths[2], "undefined", "daytime"),  # undefined weather: not compared
    ]
    result = evaluate(items, FixedClip({3: 0, 5: 0}), tmp_path / "source.csv")
    assert result["images"] == 3
    assert result["weather"]["compared"] == 2 and result["weather"]["accuracy"] == 1.0
    assert result["timeofday"]["accuracy"] == round(2 / 3, 3)
    assert result["timeofday"]["confusion"]["night -> daytime"] == 1
    assert (tmp_path / "source.csv").read_text(encoding="utf-8").startswith("image,")
