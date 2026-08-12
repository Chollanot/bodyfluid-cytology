# Streamlit app — Body-Fluid Cytology: capture / upload (multiple) -> detect -> % composition
import os, numpy as np, cv2, pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Body-Fluid Cytology AI", page_icon="🔬", layout="centered")

@st.cache_resource
def load_model():
    return YOLO(os.environ.get("MODEL_PATH", "deploy_best.pt"))
model = load_model()

st.title("🔬 Body-Fluid Cytology — Smartphone AI")
st.caption("Decision-support / educational tool — not a standalone diagnostic device.")

mode = st.radio("Input", ["🖼️ Upload (one or many)", "📷 Camera"], horizontal=True)
conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)

if mode == "📷 Camera":
    cam = st.camera_input("Capture a Wright–Giemsa field")
    files = [cam] if cam is not None else []
else:
    files = st.file_uploader("Upload one or more field images",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True) or []

def analyze(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, {}
    r = model.predict(img, conf=conf, verbose=False)[0]
    counts = {}
    if r.boxes is not None:
        for b in r.boxes:
            c = model.names[int(b.cls)]
            counts[c] = counts.get(c, 0) + 1
    return cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB), counts

def comp_df(counts):
    tot = sum(counts.values())
    return pd.DataFrame(
        [{"Cell type": c, "Count": n, "Percent (%)": round(100 * n / tot, 1)}
         for c, n in sorted(counts.items(), key=lambda kv: -kv[1])]), tot

if files:
    agg = {}
    results = []
    prog = st.progress(0.0, text="Analyzing…")
    for i, f in enumerate(files):
        ann, counts = analyze(f.getvalue())
        results.append((f.name if hasattr(f, "name") else f"capture_{i+1}", ann, counts))
        for c, n in counts.items():
            agg[c] = agg.get(c, 0) + n
        prog.progress((i + 1) / len(files), text=f"Analyzing… {i+1}/{len(files)}")
    prog.empty()

    # ---- aggregate differential across all images ----
    st.header("Aggregate differential")
    st.caption(f"Combined over {len(files)} image(s).")
    total = sum(agg.values())
    st.metric("Total cells detected", total)
    if total:
        df, _ = comp_df(agg)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("Cell type")["Percent (%)"])
        st.download_button("⬇️ Download aggregate (CSV)", df.to_csv(index=False),
                           "aggregate_composition.csv", "text/csv")
    else:
        st.info("No cells detected across the uploaded images.")

    # ---- per-image results ----
    st.header("Per-image results")
    for name, ann, counts in results:
        with st.expander(f"{name} — {sum(counts.values())} cells", expanded=(len(results) == 1)):
            if ann is not None:
                st.image(ann, use_container_width=True)
            if counts:
                dfi, _ = comp_df(counts)
                st.dataframe(dfi, hide_index=True, use_container_width=True)
            else:
                st.write("No cells detected.")
else:
    st.info("Upload one or more field images (or use the camera) to begin.")
