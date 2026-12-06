"use strict";

const $ = (id) => document.getElementById(id);
const fields = {
  weather: [["rainy", "Mưa"], ["snowy", "Tuyết"], ["foggy", "Sương mù"],
    ["clear", "Quang"], ["overcast", "U ám"], ["partly cloudy", "Mây rải rác"]],
  time: [["daytime", "Ban ngày"], ["night", "Ban đêm"], ["dawn/dusk", "Chạng vạng"]],
};
let job = null;
let originalUrl = null;

for (const select of document.querySelectorAll("[data-values]")) {
  select.add(new Option(select.hasAttribute("data-source") ? "Chưa rõ" : "Giữ nguyên", ""));
  for (const [value, label] of fields[select.dataset.values]) select.add(new Option(label, value));
}
$("weather").value = "rainy";
document.querySelector('[name="source_weather"]').value = "clear";
document.querySelector('[name="source_time"]').value = "daytime";
$("weather").addEventListener("change", () => {
  const weather = $("weather").value;
  $("density").hidden = !["rainy", "snowy"].includes(weather);
  $("density-title").textContent = weather === "snowy" ? "Độ phủ tuyết" : "Mức mưa";
});

function showPage() {
  const page = location.hash === "#benchmark" ? "benchmark" : "studio";
  for (const id of ["studio", "benchmark"]) $(id).hidden = id !== page;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${page}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", showPage);
showPage();

async function request(url, options) {
  const response = await fetch(url, options);
  let data;
  try { data = await response.json(); }
  catch { throw new Error(`Máy chủ trả về HTTP ${response.status}.`); }
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((entry) => entry.msg).join(" · ") : data.detail;
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return data;
}

function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).dataset.error = String(error);
}

async function checkHealth() {
  try {
    const health = await request("/api/health");
    $("health").textContent = health.ready ? "ComfyUI sẵn sàng" : "ComfyUI chưa sẵn sàng";
    $("health").dataset.ready = String(health.ready);
    $("health").title = health.message;
  } catch (error) {
    $("health").textContent = "Mất kết nối API";
    $("health").dataset.ready = "false";
    $("health").title = error.message;
  }
}
checkHealth();
setInterval(checkHealth, 30000);

function putImage(id, url) {
  const image = $(id);
  if (url) image.src = url;
  else image.removeAttribute("src");
  image.hidden = !url;
  image.parentElement.querySelector(".placeholder").hidden = Boolean(url);
}

function drawPolygons(ctx, polygons) {
  for (const path of polygons || []) {
    const vertices = path?.vertices;
    if (!Array.isArray(vertices) || !vertices.length ||
        !vertices.every((point) => Array.isArray(point) && point.length >= 2)) continue;
    ctx.beginPath();
    ctx.moveTo(...vertices[0]);
    for (let i = 1; i < vertices.length; i += 1) {
      if (path.types?.[i] === "C" && path.types[i + 1] === "C" && path.types[i + 2] === "C") {
        ctx.bezierCurveTo(...vertices[i], ...vertices[i + 1], ...vertices[i + 2]);
        i += 2;
      } else ctx.lineTo(...vertices[i]);
    }
    if (path.closed) ctx.closePath();
    ctx.stroke();
  }
}

function drawLabels(id) {
  const image = $(id);
  const canvas = $(`${id}-labels`);
  const labels = job?.annotation?.labels;
  canvas.hidden = !$("overlay").checked || !labels?.length || !image.naturalWidth || image.hidden;
  if (canvas.hidden || !image.clientWidth || !image.clientHeight) return;
  const [width, height] = job.manifest.size;
  const ratio = Math.min(image.clientWidth / width, image.clientHeight / height);
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = `${width * ratio}px`;
  canvas.style.height = `${height * ratio}px`;
  const ctx = canvas.getContext("2d");
  ctx.lineWidth = 1.5 / ratio;
  ctx.font = `${11 / ratio}px system-ui`;
  for (const label of labels) {
    const box = label.box2d;
    ctx.strokeStyle = "#80f4ca";
    if (box && [box.x1, box.y1, box.x2, box.y2].every((value) => Number.isFinite(Number(value)))) {
      ctx.strokeRect(Number(box.x1), Number(box.y1), box.x2 - box.x1, box.y2 - box.y1);
      if (label.category) {
        const y = Math.max(11 / ratio, box.y1 - 3 / ratio);
        ctx.strokeStyle = "#071a14";
        ctx.strokeText(label.category, Number(box.x1), y);
        ctx.fillStyle = "#ddffec";
        ctx.fillText(label.category, Number(box.x1), y);
      }
    }
    ctx.strokeStyle = "#ffd680";
    if (Array.isArray(label.poly2d)) drawPolygons(ctx, label.poly2d);
  }
}

function redraw() {
  drawLabels("original");
  drawLabels("result");
}
$("overlay").addEventListener("change", redraw);
window.addEventListener("resize", redraw);
$("original").addEventListener("load", redraw);
$("result").addEventListener("load", redraw);
const pct = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "Chưa đo";
const num = (value) => Number.isFinite(value) ? String(value) : "Chưa đo";

function reviewState() {
  const hasLabels = Boolean(job.annotation);
  $("approve").hidden = $("reject").hidden = !hasLabels;
  $("dataset").hidden = !hasLabels || job.review !== "approved";
  const states = { approved: "Đã duyệt ảnh và nhãn", rejected: "Đã loại ảnh", pending: "Chờ kiểm tra ảnh và nhãn" };
  status("review-status", hasLabels ? states[job.review] : "Ảnh này chưa có nhãn BDD100K.");
}

function setJob(data) {
  job = data;
  const files = `/api/jobs/${job.id}/files`;
  putImage("original", `${files}/original`);
  putImage("result", `${files}/image`);
  const manifest = job.manifest;
  const quality = manifest.quality;
  $("overlay").disabled = !job.annotation?.labels.length;
  $("review-panel").hidden = false;
  status("metrics", [manifest.size.join(" × "), `${quality.labeled_objects} nhãn`,
    `Edge F1 ${num(quality.edge_f1)}`, `YOLO ${pct(quality.detector?.kept_rate)}`,
    `CLIP ${quality.clip_pairwise ? (quality.clip_pairwise.pass ? "đạt" : "chưa đạt") : "chưa đo"}`,
    `${manifest.elapsed_seconds} giây`].join(" · "));
  $("image-download").href = `${files}/image`;
  $("image-download").download = manifest.output_name;
  $("workflow-download").href = `${files}/workflow`;
  $("manifest-download").href = `${files}/manifest`;
  $("dataset").href = `${files}/dataset`;
  reviewState();
  const url = new URL(location.href);
  url.searchParams.set("job", job.id);
  history.replaceState({}, "", url);
}

function clearJob() {
  job = null;
  putImage("result", null);
  $("review-panel").hidden = true;
  $("overlay").disabled = true;
  redraw();
  const url = new URL(location.href);
  url.searchParams.delete("job");
  history.replaceState({}, "", url);
}

$("input-image").addEventListener("change", () => {
  clearJob();
  status("form-status", "");
  if (originalUrl) URL.revokeObjectURL(originalUrl);
  const image = $("input-image").files[0];
  originalUrl = image ? URL.createObjectURL(image) : null;
  putImage("original", originalUrl);
});

$("edit-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = new FormData(event.currentTarget);
  if (!data.get("labels").size) data.delete("labels");
  if (!data.get("strength")) data.delete("strength");
  if (!data.get("weather") && !data.get("timeofday")) {
    status("form-status", "Chọn thời tiết hoặc thời điểm đích.", true);
    return;
  }
  $("edit-fields").disabled = true;
  clearJob();
  putImage("original", originalUrl);
  status("form-status", "Đang xử lý ảnh qua ComfyUI. Lần đầu có thể cần tải mô hình chiều sâu.");
  try {
    setJob(await request("/api/jobs", { method: "POST", body: data }));
    status("form-status", "Đã hoàn thành chuyển ảnh.");
  } catch (error) {
    status("form-status", error.message, true);
    checkHealth();
  } finally {
    $("edit-fields").disabled = false;
  }
});

async function review(statusValue) {
  const current = job;
  const data = new FormData();
  data.set("status", statusValue);
  $("approve").disabled = $("reject").disabled = true;
  try {
    const response = await request(`/api/jobs/${current.id}/review`, { method: "POST", body: data });
    if (job === current) { job.review = response.status; reviewState(); }
  } catch (error) {
    if (job === current) status("review-status", error.message, true);
  } finally {
    $("approve").disabled = $("reject").disabled = false;
  }
}
$("approve").addEventListener("click", () => review("approved"));
$("reject").addEventListener("click", () => review("rejected"));
const previous = new URL(location.href).searchParams.get("job");
if (previous) request(`/api/jobs/${encodeURIComponent(previous)}`).then(setJob)
  .catch((error) => status("form-status", error.message, true));

$("benchmark-report").addEventListener("change", async () => {
  const file = $("benchmark-report").files[0];
  $("benchmark-metrics").replaceChildren();
  if (!file) { status("benchmark-status", ""); return; }
  try {
    const report = JSON.parse(await file.text());
    const s = report.summary;
    const b = report.benchmark;
    if (!s || !b) throw new Error("Cần tệp pilot_report.json do pipeline D+ tạo.");
    const metrics = [["Số cặp đã sinh", `${num(s.total_augmented_images)} / ${num(b.planned_pairs)}`],
      ["GT giữ được trước hiệu ứng (YOLO)", pct(b.kept_rate)],
      ["Vật thể nhỏ giữ được", pct(b.small_kept_rate)], ["CLIP pairwise pass", pct(b.clip_pass_rate)],
      ["Ảnh hữu ích / giờ ở ngưỡng 0,7", num(b.useful_images_per_hour)],
      ["Ảnh sinh / giờ", num(s.pilot_images_per_hour)],
      ["Edge F1 trước hiệu ứng", num(s.mean_edge_consistency_f1)],
      ["KID × 1000 với ảnh BDD100K thật", num(b.kid_x1000)],
      ["Ảnh đã được duyệt", num(s.human_review?.approved_count)]];
    for (const [name, value] of metrics) {
      const row = $("benchmark-metrics").insertRow();
      row.insertCell().textContent = name;
      row.insertCell().textContent = value;
    }
    status("benchmark-status", b.protocol === "bdd100k_44_pairs" ? "Giao thức benchmark 44 cặp" : "Báo cáo pilot");
  } catch (error) { status("benchmark-status", error.message, true); }
});
