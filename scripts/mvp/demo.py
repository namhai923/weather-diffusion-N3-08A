"""Local dashboard for the WeatherGen rain-night pilot."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

DOCS = Path(__file__).resolve().parents[2] / "docs/mvp"
RESULTS = DOCS / "results"
LABELS = {"baseline": "Ảnh gốc", "raw": "Ảnh gốc + sinh thô", "qc": "Ảnh gốc + sinh đã QC"}
METRICS = {"mAP50": "mAP@50", "mAP50_95": "mAP@50–95", "precision": "Precision", "recall": "Recall"}

st.set_page_config(page_title="WeatherGen · Pilot mưa đêm", layout="wide")
st.title("WeatherGen · Pilot mưa đêm")
st.caption("BDD100K · YOLO11n · 30 ảnh test mưa đêm thật · Một lần train mỗi cấu hình")

summary = json.loads((RESULTS / "pilot_qc_summary.json").read_bytes())
counts = summary["manual"]
for col, title, value in zip(
    st.columns(4),
    ("Ảnh đã duyệt", "Giữ nguyên", "Giữ sau khi sửa", "Loại ảnh"),
    (summary["images"], counts.get("keep", 0), counts.get("fixed", 0), counts.get("dump", 0)),
):
    col.metric(title, value)
st.caption(
    f"Số box BDD giảm từ {summary['labels_before']} xuống {summary['labels_after']} sau QC. "
    f"YOLO tìm lại {summary['kept_rate']*100:.1f}% box tham chiếu trước khi duyệt."
)

st.subheader("Hiệu quả trên ảnh mưa đêm thật")
data = pd.read_csv(RESULTS / "ablation_metrics.csv").set_index("experiment")
metric = st.selectbox("Chỉ số", list(METRICS), format_func=METRICS.get)
table = data[list(METRICS)].rename(columns=METRICS).mul(100)
st.bar_chart(table.rename(index=LABELS)[[METRICS[metric]]], y_label="%")
st.dataframe(table.rename(index=LABELS).round(2), column_config={
    name: st.column_config.NumberColumn(format="%.2f%%") for name in METRICS.values()
})
delta = (data.loc["qc", metric] - data.loc["raw", metric]) * 100
st.write(f"QC so với nhãn thô ở chỉ số đã chọn: {delta:+.2f} điểm phần trăm.")

st.subheader("Ví dụ trước và sau QC")
examples = json.loads((RESULTS / "qc_examples.json").read_bytes())
by_id = {item["id"]: item for item in examples}
chosen = st.selectbox("Chọn ca QC", list(by_id), format_func=lambda key: by_id[key]["title"])
case = by_id[chosen]
st.write(case["detail"])
st.image(str(DOCS / "assets" / case["asset"]), width="stretch")
st.caption(f"{case['summary']}. Ảnh {case['source']} © Regents of the University of California.")
st.link_button("Mở ca này trong Review Queue", f"http://127.0.0.1:5197/#/review/{case['review_id']}")
