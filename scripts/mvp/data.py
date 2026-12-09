"""Recreate the BDD100K pilot and export the three YOLO datasets."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "docs/mvp/pilot-split.csv"
CLASSES = ["car", "truck", "bus", "train", "pedestrian", "rider", "bike", "motor",
           "traffic light", "traffic sign"]
CLASS_ID = {name: index for index, name in enumerate(CLASSES)}
CLASS_ID["person"] = CLASS_ID["pedestrian"]


def archive_index(archive, extension):
    paths = [PurePosixPath(name) for name in archive.namelist()]
    return {(path.parent.name, path.stem): str(path) for path in paths
            if path.suffix == extension and path.parent.name in {"train", "val"}}


def put_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def selection(args):
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    frames = {part: [] for part in ("train", "validation", "test", "pilot")}
    with ZipFile(args.images_zip) as images, ZipFile(args.labels_zip) as labels:
        image_paths = archive_index(images, ".jpg")
        label_paths = archive_index(labels, ".json")
        for row in manifest:
            part, source = row["split"], row["source_id"]
            key = row["official_bdd_split"], source
            name = source + ".jpg"
            jpeg = images.read(image_paths[key])
            if sha256(jpeg).hexdigest() != row["sha256"]:
                raise ValueError(f"Image bytes differ from the pilot manifest: {name}")
            record = json.loads(labels.read(label_paths[key]))
            frame, = record["frames"]
            frames[part].append({
                "name": name, "attributes": record["attributes"], "timestamp": frame["timestamp"],
                "labels": frame["objects"],
            })
            folder = args.out / part / "images"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(jpeg)

    for part, entries in frames.items():
        put_json(args.out / part / "labels.json", entries)
    archive = args.out / "pilot-kaggle-input.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        bundle.write(args.out / "pilot/labels.json", "labels.json")
        for frame in frames["pilot"]:
            name = frame["name"]
            bundle.write(args.out / "pilot/images" / name, "images/" + name)
    print(archive)


def rows_by_key(rows, key):
    result = {row[key]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate values in {key}")
    return result


def convert_labels(data, frame):
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        if image.format != "JPEG" or image.getexif().get(274, 1) != 1:
            raise ValueError("Expected an upright JPEG")
    for obj in frame["labels"]:
        rectangle = obj.get("box2d")
        if not rectangle:
            continue
        x1, y1, x2, y2 = (rectangle[key] for key in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid source-pixel box in {frame['name']}: {rectangle}")
        coords = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                  (x2 - x1) / width, (y2 - y1) / height)
        yield f"{CLASS_ID[obj['category']]} " + " ".join(f"{coordinate:.9f}" for coordinate in coords)


def write_sample(output, split, name, jpeg, frame):
    filename = PurePosixPath(name)
    if filename.name != name or filename.suffix != ".jpg":
        raise ValueError(f"Invalid image filename: {name}")
    boxes = list(convert_labels(jpeg, frame))
    if len(set(boxes)) != len(boxes):
        raise ValueError(f"Duplicate YOLO boxes: {name}")
    output.writestr(f"images/{split}/{name}", jpeg)
    output.writestr(f"labels/{split}/{filename.stem}.txt", "\n".join(boxes) + "\n" if boxes else "")
    return len(boxes)


def pack_train(args):
    counts = {}
    seen_sources = set()
    seen_hashes = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(".tmp")
    with ZipFile(args.generated) as raw, ZipFile(args.review) as review, ZipFile(partial, "w", ZIP_DEFLATED) as out:
        source_labels = rows_by_key(json.loads(raw.read("sources/labels.json")), "name")
        clean_labels = rows_by_key(json.loads(review.read("labels.json")), "source")
        decisions = rows_by_key(list(csv.DictReader(StringIO(review.read("decisions.csv").decode("utf-8-sig")))), "source")
        if source_labels.keys() != decisions.keys():
            raise ValueError("Every generated source needs exactly one review decision")
        if {source for source, row in decisions.items() if row["human_decision"] in {"keep", "fixed"}} != clean_labels.keys():
            raise ValueError("Review decisions and exported labels disagree")
        if any(row["human_decision"] not in {"keep", "fixed", "dump"} for row in decisions.values()):
            raise ValueError("Unknown review decision")

        train_sources = set()
        for original, target in (("train", "train_base"), ("validation", "val"), ("test", "test")):
            directory = args.pilot / original
            index = rows_by_key(json.loads((directory / "labels.json").read_bytes()), "name")
            if original == "train":
                train_sources = set(index)
            for name, frame in index.items():
                jpeg = (directory / "images" / name).read_bytes()
                digest = sha256(jpeg).hexdigest()
                if name in seen_sources or digest in seen_hashes:
                    raise ValueError(f"Duplicate source or JPEG across BDD splits: {name}")
                seen_sources.add(name)
                seen_hashes.add(digest)
                write_sample(out, target, name, jpeg, frame)
            counts[target] = len(index)
        if not source_labels.keys() <= train_sources:
            raise ValueError("Generated sources must belong to the original train split")

        counts["train_raw"] = len(source_labels)
        counts["train_qc"] = len(clean_labels)
        for source, frame in source_labels.items():
            name = decisions[source]["image"]
            jpeg = raw.read(f"results/{Path(source).stem}_rain_night.jpg")
            write_sample(out, "train_raw", name, jpeg, frame)
            if source in clean_labels:
                clean = clean_labels[source]
                if clean["name"] != name or review.read(f"images/{name}") != jpeg:
                    raise ValueError(f"Raw and QC image differ for source {source}")
                write_sample(out, "train_qc", name, jpeg, clean)

        for experiment, extra in (("baseline", None), ("raw", "train_raw"), ("qc", "train_qc")):
            train = ["images/train_base"]
            if extra and counts[extra]:
                train.append(f"images/{extra}")
            out.writestr(f"{experiment}.yaml",
                         f"train: {json.dumps(train)}\nval: images/val\ntest: images/test\n"
                         f"names: {json.dumps(CLASSES)}\n")
        out.writestr("qc/decisions.csv", review.read("decisions.csv"))
        out.writestr("qc/labels.json", review.read("labels.json"))
    partial.replace(args.out)
    print(args.out, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare", help="extract the fixed pilot from BDD100K archives")
    stage.add_argument("--images-zip", type=Path, required=True)
    stage.add_argument("--labels-zip", type=Path, required=True)
    stage.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    stage.add_argument("--out", type=Path, default=Path("outputs/night-rain-pilot"))
    stage.set_defaults(handler=selection)

    pack = commands.add_parser("pack", help="package the raw and cleaned datasets for YOLO")
    for name in ("pilot", "generated", "review", "out"):
        pack.add_argument(f"--{name}", type=Path, required=True)
    pack.set_defaults(handler=pack_train)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
