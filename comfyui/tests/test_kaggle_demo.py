from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from zipfile import ZipFile

from PIL import Image

from bdd_augment.kaggle_demo import demo_from_archive, demo_from_runs


def test_kaggle_demo_preserves_images_labels_and_provenance(tmp_path):
    source = BytesIO()
    rendered = BytesIO()
    Image.new("RGB", (64, 96), "#aaccee").save(source, format="JPEG")
    Image.new("RGB", (64, 96), "#667788").save(rendered, format="JPEG")
    annotation = {
        "name": "rain.jpg",
        "labels": [
            {
                "id": 17,
                "category": "</script>",
                "poly2d": [{"vertices": [[3, 4], [5, 6]], "types": "LL"}],
            }
        ],
    }
    manifest = {
        "source_name": "source.jpg",
        "output_name": annotation["name"],
        "source": {"weather": "clear", "timeofday": "daytime"},
        "target": {"weather": "rainy", "timeofday": "daytime"},
        "workflow_version": "d-plus-2",
        "density": "medium",
        "elapsed_seconds": 39.04,
    }
    notebook_url = "https://www.kaggle.com/code/example/bdd100k"
    output_url = notebook_url + "/output?scriptVersionId=123"
    links = {"notebook_url": notebook_url, "output_url": output_url}

    archive_path = tmp_path / "pilot_candidates.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("source/source.jpg", source.getvalue())
        archive.writestr("images/rain.jpg", rendered.getvalue())
        archive.writestr("labels_candidates.json", json.dumps([annotation]))
        archive.writestr("manifests/rain.json", json.dumps(manifest))

    folder = tmp_path / "run"
    candidate = folder / "candidates/00001"
    candidate.mkdir(parents=True)
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(source.getvalue())
    (candidate / "rain.jpg").write_bytes(rendered.getvalue())
    (candidate / "labels_candidate.json").write_text(json.dumps([annotation]), encoding="utf-8")
    item = {**manifest, "source_path": str(source_path), "folder": "candidates/00001"}
    (folder / "batch_index.json").write_text(json.dumps({"items": [item]}), encoding="utf-8")
    (folder / "reviews.json").write_text(json.dumps({"rain.jpg": "approved"}), encoding="utf-8")

    from_archive = demo_from_archive(archive_path, tmp_path / "pilot.html", **links)
    from_run = demo_from_runs([folder], tmp_path / "weather_demo.html", **links)
    combined = demo_from_archive(
        archive_path, tmp_path / "combined.html", additional_archives=[archive_path], **links
    )
    merged_payload = re.search(
        r'id="demo-data" type="application/json">(.*?)</script>',
        combined.read_text(encoding="utf-8"),
    )
    assert merged_payload
    assert len(json.loads(merged_payload[1])["cases"]) == 2
    assert demo_from_runs([], tmp_path / "empty.html") is None
    assert from_run is not None
    for demo, status in [(from_archive, "pending"), (from_run, "approved")]:
        page = demo.read_text(encoding="utf-8")
        payload = re.search(r'id="demo-data" type="application/json">(.*?)</script>', page)
        assert payload
        data = json.loads(payload[1])
        assert {key: data[key] for key in links} == links
        [case] = data["cases"]
        assert case["review"] == status
        assert case["annotation"] == annotation
        assert case["size"] == [64, 96]
        assert case["seconds"] == 39.04
        assert case["workflow"] == "d-plus-2"
        assert base64.b64decode(case["source"].split(",", 1)[1]) == source.getvalue()
        assert base64.b64decode(case["image"].split(",", 1)[1]) == rendered.getvalue()
