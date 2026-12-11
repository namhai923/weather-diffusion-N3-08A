"""Draw supplied object labels on a preview while preserving the source pixels on disk."""

from PIL import Image, ImageDraw

from weather_gen.boxes import box_slices

_COLORS = {
    "car": "#44caff",
    "truck": "#f8b840",
    "bus": "#ffa74a",
    "traffic light": "#65e59a",
    "traffic sign": "#d6a3ff",
    "person": "#ff8696",
    "pedestrian": "#ff8696",
    "rider": "#f3df77",
    "bike": "#f3df77",
}


def draw_input_labels(image: Image.Image, labels) -> Image.Image:
    """Overlay the supplied coordinates in the original frame, with stable label indices."""
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    captions = []
    for index, label in enumerate(labels):
        region = box_slices(label, (image.height, image.width))
        if region is None:
            continue
        y, x = region
        category = label.get("category") or "object"
        color = _COLORS.get(category, "#edf0f7")
        draw.rectangle((x.start, y.start, x.stop - 1, y.stop - 1), outline=color, width=2)
        captions.append((x.start, y.start, y.stop, f"{index} {category}", color))

    used = []
    for x, top, bottom, title, color in captions:
        width = round(draw.textlength(title)) + 5
        x = max(0, min(x, image.width - width))
        candidates = (top - 13, bottom + 1, top - 26)
        for y in candidates:
            rect = (x, y, x + width, y + 12)
            if (
                0 <= y
                and rect[3] < image.height
                and not any(
                    rect[0] < r[2] and r[0] < rect[2] and rect[1] < r[3] and r[1] < rect[3]
                    for r in used
                )
            ):
                draw.rectangle(rect, fill="#14212f")
                draw.text((x + 2, y), title, fill=color)
                used.append(rect)
                break
    return overlay
