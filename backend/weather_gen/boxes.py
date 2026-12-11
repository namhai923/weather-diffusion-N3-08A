"""Ground-truth box helpers: (x1, y1, x2, y2) tuples and BDD label dicts read the same way."""

from math import ceil, floor


def box_dict(box) -> dict:
    """{"x1", "y1", "x2", "y2"} from an (x1, y1, x2, y2) sequence or a BDD label dict
    (with or without "box2d"); {} if the box has no coordinates."""
    if isinstance(box, dict):
        if "box" in box:
            return box_dict(box["box"])
        b = box.get("box2d", box)
        if not all(k in b for k in ("x1", "y1", "x2", "y2")):
            return {}
        return {k: float(b[k]) for k in ("x1", "y1", "x2", "y2")}
    if box is not None and len(box) >= 4:
        return dict(zip(("x1", "y1", "x2", "y2"), (float(v) for v in box[:4])))
    return {}


def box_slices(box, shape, *, pad: int = 0, scale: tuple[float, float] = (1.0, 1.0)):
    """(rows, cols) slices covering box in an array of shape (h, w, ...): coordinates scaled by
    scale=(sx, sy), rounded outward and padded by pad px, clipped to the array. None if empty."""
    b = box_dict(box)
    if not b:
        return None
    h, w = shape[:2]
    sx, sy = scale
    x1, y1 = max(0, floor(b["x1"] * sx) - pad), max(0, floor(b["y1"] * sy) - pad)
    x2, y2 = min(w, ceil(b["x2"] * sx) + pad), min(h, ceil(b["y2"] * sy) + pad)
    if x1 >= x2 or y1 >= y2:
        return None
    return slice(y1, y2), slice(x1, x2)


def box_xyxy(box):
    b = box_dict(box)
    return (b["x1"], b["y1"], b["x2"], b["y2"]) if b else None
