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
st.image(str(DOCS / "assets/qc-example.jpg"), width="stretch")
st.caption(
    "Ảnh 16a98dc3-c4e841ab. YOLO gợi ý bus ở vị trí xe đã có box car. Người duyệt giữ một box car. "
    "Ảnh nguồn BDD100K © Regents of the University of California."
)
