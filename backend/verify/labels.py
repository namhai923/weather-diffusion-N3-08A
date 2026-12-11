"""Ground-truth labels: BDD100K label files (2018 and 2020 det formats) or a simple list."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .matching import BDD_TO_COCO, Box


@dataclass(frozen=True)
class GTBox:
    box: Box  # x1, y1, x2, y2 in source pixels
    category: Optional[str]  # BDD category as written in the label file (None: unknown)

    @property
    def coco_class(self) -> Optional[str]:
        """Detector class this box is checked against (None: not checkable, e.g. traffic sign)."""
        return BDD_TO_COCO.get(self.category)

    @property
    def protected_box(self):
        """As the generator's protected_boxes takes it, with the category when known: traffic
        signs and lights get their details restored more strongly."""
        return {"box": self.box, "category": self.category} if self.category else self.box


@dataclass(frozen=True)
class LabeledImage:
    name: str  # file name, e.g. "b1c66a42-6f7d68ca.jpg"
    boxes: tuple[GTBox, ...]
    weather: Optional[str] = None  # BDD attributes, None when the file has none
    timeofday: Optional[str] = None

    @property
    def clear_day(self) -> bool:
        """BDD clear daytime image (True when the label file has no attributes)."""
        return self.weather in (None, "clear") and self.timeofday in (None, "daytime")


def _box2d(label: dict) -> Optional[Box]:
    b = label.get("box2d")
    if not b:
        return None
    return (float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]))


def load_labels(path: Path) -> list[LabeledImage]:
    """Read a label file. Formats:
    - BDD100K 2018 / 2020 det: [{"name", "attributes": {"weather", "timeofday"},
      "labels": [{"category", "box2d": {"x1", "y1", "x2", "y2"}}]}]
    - simple: [{"file", "boxes": [[x1, y1, x2, y2], ...], "labels": [category, ...]}]
    Entries without box2d (lanes, drivable area) are skipped."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):  # {"frames": [...]} or {name: entry}
        data = data.get("frames") or list(data.values())
    images = []
    for entry in data:
        if "file" in entry:
            boxes = tuple(
                GTBox(tuple(float(v) for v in box[:4]), category)
                for box, category in zip(entry["boxes"], entry["labels"], strict=True)
            )
            images.append(LabeledImage(entry["file"], boxes))
            continue
        attrs = entry.get("attributes") or {}
        boxes = tuple(
            GTBox(box, label["category"])
            for label in entry.get("labels") or ()
            if (box := _box2d(label)) is not None
        )
        images.append(
            LabeledImage(entry["name"], boxes, attrs.get("weather"), attrs.get("timeofday"))
        )
    return images
