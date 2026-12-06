"""Export a single, offline HTML comparison page from a Kaggle run or pilot ZIP."""

from __future__ import annotations

import argparse
import base64
import json
from collections.abc import Iterable
from io import BytesIO
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit
from zipfile import ZipFile

from PIL import Image

DEFAULT_DEMO_LIMIT = 8
_TEMPLATE = Path(__file__).with_name("web_ui") / "kaggle_demo.html"


def _kaggle_link(value: str) -> str:
    if not value:
        return ""
    url = urlsplit(value)
    if url.scheme != "https" or url.netloc.lower() not in {"www.kaggle.com", "kaggle.com"}:
        raise ValueError("Liên kết demo phải là URL HTTPS trên Kaggle.")
    return value


def _image_data(content: bytes) -> tuple[str, tuple[int, int]]:
    with Image.open(BytesIO(content)) as image:
        media_type = Image.MIME.get(image.format or "")
        if media_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError("Demo hỗ trợ ảnh JPEG, PNG và WebP.")
        size = image.size
    return f"data:{media_type};base64,{base64.b64encode(content).decode('ascii')}", size


def _case(
    source: bytes,
    output: bytes,
    annotation: dict[str, Any],
    manifest: dict[str, Any],
    review: str,
) -> dict[str, Any]:
    source_uri, source_size = _image_data(source)
    output_uri, output_size = _image_data(output)
    if source_size != output_size:
        raise ValueError(f"Kích thước không khớp cho {annotation['name']}.")
    return {
        "source": source_uri,
        "image": output_uri,
        "size": output_size,
        "annotation": annotation,
        "source_name": manifest["source_name"],
        "source_conditions": manifest.get("source", {}),
        "target": manifest.get("target", annotation.get("attributes", {})),
        "seconds": manifest.get("elapsed_seconds"),
        "density": manifest.get("density"),
        "workflow": manifest.get("workflow_version"),
        "review": review,
    }


def _write_page(
    cases: list[dict[str, Any]], output: Path, notebook_url: str, output_url: str
) -> Path:
    if not cases:
        raise ValueError("Chưa có cặp ảnh thành công để tạo demo.")
    payload = {
        "cases": cases,
        "notebook_url": _kaggle_link(notebook_url),
        "output_url": _kaggle_link(output_url),
    }
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    page = _TEMPLATE.read_text(encoding="utf-8").replace(
        "__DEMO_PAYLOAD__", encoded.replace("<", "\\u003c")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


def demo_from_runs(
    folders: Iterable[Path],
    output: Path,
    *,
    notebook_url: str = "",
    output_url: str = "",
    limit: int = DEFAULT_DEMO_LIMIT,
) -> Path | None:
    """Read the successful items and source photos from the current notebook session."""
    if limit < 1:
        raise ValueError("Demo cần ít nhất một ảnh.")
    groups = []
    for folder in folders:
        index = json.loads((folder / "batch_index.json").read_text(encoding="utf-8"))
        reviews_file = folder / "reviews.json"
        reviews = (
            json.loads(reviews_file.read_text(encoding="utf-8")) if reviews_file.exists() else {}
        )
        groups.append(
            [(folder, item, reviews.get(item["output_name"], "pending")) for item in index["items"]]
        )

    cases = []
    for round_items in zip_longest(*groups):
        for entry in round_items:
            if entry is None:
                continue
            folder, item, review = entry
            candidate = folder / item["folder"]
            [annotation] = json.loads(
                (candidate / "labels_candidate.json").read_text(encoding="utf-8")
            )
            cases.append(
                _case(
                    Path(item["source_path"]).read_bytes(),
                    (candidate / item["output_name"]).read_bytes(),
                    annotation,
                    item,
                    review,
                )
            )
            if len(cases) == limit:
                return _write_page(cases, output, notebook_url, output_url)
    return _write_page(cases, output, notebook_url, output_url) if cases else None


def demo_from_archive(
    archive_path: Path,
    output: Path,
    *,
    notebook_url: str = "",
    output_url: str = "",
    limit: int = DEFAULT_DEMO_LIMIT,
    additional_archives: Iterable[Path] = (),
) -> Path:
    """Export a demo from pilot ZIPs that contain their source photos."""
    if limit < 1:
        raise ValueError("Demo cần ít nhất một ảnh.")
    cases = []
    for path in (archive_path, *additional_archives):
        cases.extend(_archive_cases(path, limit - len(cases)))
        if len(cases) == limit:
            break
    return _write_page(cases, output, notebook_url, output_url)


def _archive_cases(archive_path: Path, limit: int) -> list[dict[str, Any]]:
    cases = []
    with ZipFile(archive_path) as archive:
        records = {row["name"]: row for row in json.loads(archive.read("labels_candidates.json"))}
        for path in sorted(archive.namelist()):
            if not path.startswith("manifests/") or not path.endswith(".json"):
                continue
            manifest = json.loads(archive.read(path))
            source_name = PurePosixPath(manifest["source_name"]).name
            output_name = manifest["output_name"]
            cases.append(
                _case(
                    archive.read(f"source/{source_name}"),
                    archive.read(f"images/{output_name}"),
                    records[output_name],
                    manifest,
                    "pending",
                )
            )
            if len(cases) == limit:
                break
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--notebook-url", default="")
    parser.add_argument("--output-url", default="")
    parser.add_argument("--limit", type=int, default=DEFAULT_DEMO_LIMIT)
    parser.add_argument("--add-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    demo_from_archive(
        args.archive,
        args.output,
        notebook_url=args.notebook_url,
        output_url=args.output_url,
        limit=args.limit,
        additional_archives=args.add_archive,
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
