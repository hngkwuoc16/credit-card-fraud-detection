"""Demo Streamlit cho model phát hiện giao dịch thẻ tín dụng gian lận.

Chạy (từ thư mục gốc của project):  streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.evaluation import evaluate_scores
from src.predict import REQUIRED_COLUMNS, FraudDetector

SAMPLE_PATH = PROJECT_ROOT / "app" / "sample_transactions.csv"
RESULTS_PATH = PROJECT_ROOT / "reports" / "final_results.json"
SHOW_FEATURES = ["Amount", "V14", "V17", "V10", "V12", "V4"]

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def get_detector() -> FraudDetector:
    return FraudDetector.load(PROJECT_ROOT / "models")


@st.cache_data
def get_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH, index_col="orig_index")


detector = get_detector()
sample = get_sample()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Thiết lập")
threshold_options = sorted(set(np.round(np.logspace(-3, 0, 61), 4)) | {round(detector.threshold, 4)})
threshold = st.sidebar.select_slider(
    "Ngưỡng gắn cờ (xác suất fraud ≥ ngưỡng)", options=threshold_options,
    value=round(detector.threshold, 4),
    help="Mặc định là ngưỡng tối thiểu chi phí trên tập validation. Ngưỡng thấp: bắt nhiều fraud hơn nhưng báo nhầm nhiều hơn.")
review_cost = st.sidebar.number_input("Chi phí kiểm tra mỗi cảnh báo (USD)", 0.0, 100.0, 3.0, 0.5)
st.sidebar.caption(f"Model: {detector.meta['model']}  \nKiến trúc: {detector.meta['architecture']}")

# ----------------------------------------------------------------------------- header
st.title("💳 Phát hiện giao dịch thẻ tín dụng gian lận")
st.write(
    "Model: **MLP (PyTorch), trung bình 5 seed**, train trên 170k giao dịch thật của chủ thẻ châu Âu "
    "(dataset ULB/Kaggle). Các feature V1–V28 đã được ẩn danh bằng PCA nên không thể nhập tay có ý nghĩa — "
    "demo dùng **200 giao dịch lấy từ tập test** (model chưa từng thấy) hoặc file CSV bạn tải lên."
)

tab_one, tab_batch, tab_about = st.tabs(["🔍 Một giao dịch", "📄 Chấm điểm file CSV", "ℹ️ Về model"])

# ----------------------------------------------------------------------------- tab 1
with tab_one:
    c1, c2, c3 = st.columns(3)
    if "tx_id" not in st.session_state:
        st.session_state.tx_id = int(sample.index[0])
    rng = np.random.default_rng()
    if c1.button("🎲 Giao dịch fraud ngẫu nhiên"):
        st.session_state.tx_id = int(rng.choice(sample.index[sample["Class"] == 1]))
    if c2.button("🎲 Giao dịch bình thường ngẫu nhiên"):
        st.session_state.tx_id = int(rng.choice(sample.index[sample["Class"] == 0]))
    tx_id = c3.selectbox("…hoặc chọn theo mã", sample.index.tolist(),
                         index=sample.index.get_loc(st.session_state.tx_id))
    st.session_state.tx_id = tx_id

    tx = sample.loc[[tx_id]]
    proba = float(detector.predict_proba(tx)[0])
    flagged = proba >= threshold
    truth = "FRAUD" if tx["Class"].iloc[0] == 1 else "Bình thường"

    m1, m2, m3 = st.columns(3)
    m1.metric("Xác suất fraud", f"{proba:.2%}")
    m2.metric("Quyết định", "🚩 GẮN CỜ" if flagged else "✅ Cho qua", help=f"Ngưỡng hiện tại: {threshold:.4f}")
    m3.metric("Nhãn thật", truth)
    st.progress(min(proba, 1.0))

    if flagged and truth == "FRAUD":
        st.success("Đúng: model bắt được giao dịch gian lận.")
    elif not flagged and truth == "Bình thường":
        st.success("Đúng: giao dịch bình thường được cho qua.")
    elif flagged:
        st.warning("Báo nhầm (false positive): giao dịch bình thường bị gắn cờ → tốn công kiểm tra.")
    else:
        st.error(f"Bỏ sót (false negative): mất {tx['Amount'].iloc[0]:,.2f} USD.")

    hour = (tx["Time"].iloc[0] % 86400) / 3600
    normal_median = sample.loc[sample["Class"] == 0, SHOW_FEATURES].median()
    view = pd.DataFrame({"Giao dịch này": tx[SHOW_FEATURES].iloc[0], "Trung vị giao dịch bình thường": normal_median})
    st.caption(f"Giờ trong ngày (giả định Time=0 là 0h): {hour:.1f}h. "
               "V14, V17, V10, V12 rất âm và V4 rất dương là dấu hiệu fraud mạnh nhất (xem EDA).")
    st.dataframe(view.round(3))

# ----------------------------------------------------------------------------- tab 2
with tab_batch:
    uploaded = st.file_uploader("CSV với các cột Time, V1..V28, Amount (cột Class nếu có sẽ dùng để chấm điểm)", type="csv")
    df = pd.read_csv(uploaded) if uploaded else sample.reset_index()
    st.caption("Đang dùng: " + ("file của bạn" if uploaded else f"mẫu demo ({len(df)} giao dịch từ tập test)"))

    try:
        scored = df.join(detector.predict(df, threshold))
    except ValueError as err:
        st.error(str(err))
        st.stop()

    k1, k2 = st.columns(2)
    k1.metric("Số giao dịch", f"{len(scored):,}")
    k2.metric("Bị gắn cờ", f"{int(scored['flagged'].sum()):,}")

    if "Class" in scored.columns and scored["Class"].nunique() == 2:
        m = evaluate_scores(scored["Class"], scored["fraud_probability"], threshold)
        missed_loss = scored.loc[(scored["Class"] == 1) & ~scored["flagged"], "Amount"].sum()
        cost = review_cost * m["alerts"] + missed_loss
        no_model = scored.loc[scored["Class"] == 1, "Amount"].sum()
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Precision", f"{m['precision']:.2%}")
        e2.metric("Recall", f"{m['recall']:.2%}")
        e3.metric("PR-AUC", f"{m['PR_AUC']:.3f}")
        e4.metric("Chi phí ước tính", f"{cost:,.0f} USD", delta=f"{cost - no_model:,.0f} so với không dùng model",
                  delta_color="inverse")
        st.write(pd.DataFrame([[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
                              index=["Thật: bình thường", "Thật: fraud"],
                              columns=["Dự đoán: cho qua", "Dự đoán: gắn cờ"]))

    st.subheader("Giao dịch rủi ro cao nhất")
    cols = ["fraud_probability", "flagged", "Amount"] + (["Class"] if "Class" in scored.columns else [])
    st.dataframe(scored.sort_values("fraud_probability", ascending=False)[cols].head(30)
                 .style.format({"fraud_probability": "{:.4f}", "Amount": "{:,.2f}"}))
    st.download_button("⬇️ Tải kết quả (CSV)", scored.to_csv(index=False).encode(), "scored_transactions.csv", "text/csv")

# ----------------------------------------------------------------------------- tab 3
with tab_about:
    st.markdown(f"""
**Pipeline:** bỏ dòng trùng → chia stratified 60/20/20 → RobustScaler (V1–V28), log1p + RobustScaler (Amount),
giờ trong ngày → sin/cos → MLP 31→64→32→1 (ReLU, dropout 0.2), early stopping trên phần train tách riêng,
5 seed lấy trung bình → ngưỡng chọn trên validation để tối thiểu chi phí (kiểm tra 3 USD/cảnh báo, bỏ sót mất đúng số tiền giao dịch).

**Ngưỡng mặc định:** {detector.threshold:.4f} — thấp hơn nhiều so với 0.5 vì bỏ sót một fraud đắt hơn kiểm tra một cảnh báo.
""")
    if RESULTS_PATH.exists():
        res = json.loads(RESULTS_PATH.read_text())
        table = pd.DataFrame(res["test_pr_auc"]).T
        table["out-of-time (ngày 2)"] = pd.Series(res["out_of_time_day2_pr_auc"])
        st.markdown("**PR-AUC trên tập TEST (khoảng tin cậy 95%) và kiểm tra out-of-time:**")
        st.dataframe(table.round(3))
    st.markdown("""
**Hạn chế:** dữ liệu chỉ 2 ngày; feature đã ẩn danh nên không giải thích được nghiệp vụ; khoảng 10–20% fraud
trông giống hệt giao dịch bình thường trên các feature hiện có và không model nào ở đây bắt được;
ngưỡng chọn trên validation cho recall trên test thấp hơn khoảng 10 điểm phần trăm.
""")
