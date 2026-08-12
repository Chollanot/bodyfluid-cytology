# Streamlit app — Body-Fluid Cytology: capture/upload -> detect -> % composition
import os, io, numpy as np, cv2, pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Body-Fluid Cytology AI", page_icon="🔬", layout="centered")

@st.cache_resource
def load_model():
    return YOLO(os.environ.get("MODEL_PATH", "deploy_best.pt"))
model = load_model()

st.title("🔬 Body-Fluid Cytology — Smartphone AI")
st.caption("Decision-support / educational tool — not a standalone diagnostic device.")

mode = st.radio("Input", ["📷 Camera", "🖼️ Upload"], horizontal=True)
img_file = (st.camera_input("Capture a Wright–Giemsa field through the eyepiece")
            if mode == "📷 Camera"
            else st.file_uploader("Upload a field image", type=["jpg", "jpeg", "png"]))
conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)

if img_file is not None:
    img = cv2.imdecode(np.frombuffer(img_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    with st.spinner("Analyzing…"):
        r = model.predict(img, conf=conf, verbose=False)[0]
    st.image(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB), use_container_width=True,
             caption="Detected cells")
    counts = {}
    if r.boxes is not None:
        for b in r.boxes:
            c = model.names[int(b.cls)]
            counts[c] = counts.get(c, 0) + 1
    total = sum(counts.values())
    st.metric("Total cells detected", total)
    if total:
        df = pd.DataFrame(
            [{"Cell type": c, "Count": n, "Percent (%)": round(100 * n / total, 1)}
             for c, n in sorted(counts.items(), key=lambda kv: -kv[1])])
        st.subheader("Differential composition")
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("Cell type")["Percent (%)"])
        st.download_button("⬇️ Download result (CSV)", df.to_csv(index=False),
                           "composition.csv", "text/csv")
    else:
        st.info("No cells detected. Try a clearer field or lower the confidence threshold.")
