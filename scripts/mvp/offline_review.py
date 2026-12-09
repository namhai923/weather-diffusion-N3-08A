"""Import a Kaggle result ZIP into the existing Review Queue without a GPU backend."""
import argparse
import base64
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import webbrowser
import zipfile

ROOT = Path(__file__).resolve().parent
SITE = ROOT.parents[1] / "frontend" / "dist"
HOST = "127.0.0.1"
PORT = 5197
URL = f"http://{HOST}:{PORT}"
LIMIT = 45 * 1024 * 1024

IMPORT_PAGE = """<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WeatherGen · QC cục bộ</title>
<style>
body{font:1rem/1.55 system-ui,sans-serif;background:#f5f7fa;color:#172030;margin:0}
main{max-width:42rem;margin:10vh auto;padding:2rem;background:white;border:1px solid #dce2ea;border-radius:1rem}
h1{line-height:1.15}label,output{display:block;margin:1rem 0}
button{padding:.7rem 1rem;background:#173f74;color:white;border:0;border-radius:.4rem;font:inherit}
button:disabled{opacity:.6}a{color:#14528e}input{display:block;margin-top:.55rem;max-width:100%}
</style>
<main>
<h1>QC ảnh mưa đêm</h1>
<form id="load">
<label>Gói kết quả từ Kaggle
<input type="file" id="archive" accept=".zip,application/zip" required>
</label>
<button id="import" type="submit">Nhập ảnh vào Review Queue</button>
</form>
<output id="status" aria-live="polite"></output>
<a href="/#/review">Mở Review Queue</a>
</main>
<script>
const form = document.querySelector('#load')
const status = document.querySelector('#status')
const button = document.querySelector('#import')

function database() {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('weathergen', 1)
    open.onupgradeneeded = () => open.result.createObjectStore('review', {keyPath: 'id'})
    open.onsuccess = () => resolve(open.result)
    open.onerror = () => reject(open.error)
  })
}
function save(db, rows) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('review', 'readwrite')
    const store = tx.objectStore('review')
    let added = 0
    tx.oncomplete = () => resolve(added)
    tx.onabort = () => reject(tx.error)
    for (const row of rows) {
      const before = Uint8Array.from(atob(row.source), c => c.charCodeAt(0))
      const item = {...row, source: new Blob([before], {type: 'image/jpeg'})}
      const lookup = store.get(item.id)
      lookup.onsuccess = () => {
        if (!lookup.result) {
          store.add(item)
          added += 1
        }
      }
    }
  })
}
form.addEventListener('submit', async event => {
  event.preventDefault()
  button.disabled = true
  status.textContent = 'Đang đọc ZIP…'
  try {
    const archive = document.querySelector('#archive').files[0]
    const response = await fetch('/import-result', {method: 'POST', body: archive})
    const payload = await response.json()
    if (!response.ok) throw new Error(payload.error)
    const db = await database()
    try {
      const n = await save(db, payload.items)
      status.textContent = 'Đã thêm ' + n + ' ảnh. Mở Review Queue để duyệt.'
    } finally {
      db.close()
    }
  } catch (error) {
    status.textContent = error.message
  } finally {
    button.disabled = false
  }
})
</script>
"""


def jpeg(data):
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Gói kết quả chứa ảnh không phải JPEG.")
    return base64.b64encode(data).decode("ascii")


def load_items(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        infos = bundle.infolist()
        names = {info.filename for info in infos}
        if len(infos) > 120 or len(names) != len(infos) or sum(i.file_size for i in infos) > LIMIT:
            raise ValueError("Gói kết quả vượt giới hạn hoặc trùng tên file.")
        manifest = json.loads(bundle.read("manifest.json"))
        if manifest["version"] != 1 or manifest["condition"] != "rain_night":
            raise ValueError("Chọn gói mưa đêm do notebook pilot xuất.")
        weather = manifest["weather"]
        if (weather["source_timeofday"] != "daytime" or weather["sun_altitude_angle"] >= -10
                or weather["precipitation"] <= 0):
            raise ValueError("Metadata thời tiết của gói không khớp mưa đêm.")
        labels = json.loads(bundle.read("sources/labels.json"))
        if not 1 <= len(labels) <= 20:
            raise ValueError("Gói pilot cần từ 1 đến 20 ảnh.")
        items = []
        for frame in labels:
            name = frame["name"]
            if not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{8}\.jpg", name):
                raise ValueError(f"Tên ảnh BDD không hợp lệ: {name}")
            stem = name[:-4]
            result = f"results/{stem}_rain_night"
            before = bundle.read(f"sources/images/{name}")
            after = bundle.read(f"{result}.jpg")
            record = json.loads(bundle.read(f"{result}.json"))
            if record["source"] != name or record["condition"] != "rain_night":
                raise ValueError(f"Metadata không khớp ảnh {name}.")
            verification = record.pop("verification")
            boxes = [
                {"category": row["category"], "box": [row["box2d"][k] for k in ("x1", "y1", "x2", "y2")]}
                for row in frame["labels"] if row.get("box2d")
            ]
            if not boxes or len(boxes) != verification["gt_boxes"]:
                raise ValueError(f"Số box nguồn không khớp kết quả Verify: {name}")
            ident = hashlib.sha256(name.encode("ascii") + after + json.dumps(weather, sort_keys=True).encode()).hexdigest()[:24]
            items.append({
                "id": f"kaggle-{ident}", "sourceName": name, "source": jpeg(before),
                "weather": weather, "weatherId": "rain_night", "weatherName": "Rainy · Night",
                "useDiffusion": manifest["use_diffusion"], "labels": boxes,
                "result": {
                    "image": jpeg(after), "meta": record,
                    "verification": {**verification, "label_source": "labels"},
                },
                "edited": None, "decision": None, "decidedAt": None, "addedAt": manifest["created_at"],
                "requested": True,
            })
    return items


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def end_headers(self):
        self.send_header("Content-Security-Policy", "connect-src 'self'; frame-ancestors 'none'")
        super().end_headers()

    def reply(self, status, payload, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/import.html":
            self.reply(200, IMPORT_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/import-result" or self.headers.get("Origin") != URL:
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= LIMIT:
                raise ValueError("Dung lượng ZIP vượt giới hạn.")
            result = {"items": load_items(self.rfile.read(size))}
            status = 200
        except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as error:
            result = {"error": str(error)}
            status = 400
        self.reply(status, json.dumps(result).encode("utf-8"), "application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    URL = f"http://{HOST}:{args.port}"
    if not (SITE / "index.html").is_file():
        raise SystemExit("Chạy npm run build trong frontend trước.")
    with ThreadingHTTPServer((HOST, args.port), Handler) as server:
        print(f"QC cục bộ: {URL}/import.html", flush=True)
        webbrowser.open(f"{URL}/import.html")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
