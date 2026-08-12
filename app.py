# Streamlit app — Body-Fluid Cytology: capture / upload (multiple) -> detect -> % composition
# Memory-safe for the free tier: downscales large inputs, stores only small preview images,
# processes one file at a time, and never lets one bad image break the batch.
import os, numpy as np, cv2, pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Body-Fluid Cytology AI", page_icon="🔬", layout="centered")
MAX_SIDE_INFER = 1600     # cap longest side before inference (keeps quality, saves RAM)
PREVIEW_W      = 900      # width of stored/displayed annotated preview
MAX_BATCH      = 20       # safety cap for the free tier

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

def resize_max(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w*s), int(h*s))) if s < 1 else img

def analyze(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, {}
    img = resize_max(img, MAX_SIDE_INFER)
    r = model.predict(img, conf=conf, verbose=False)[0]
    counts = {}
    if r.boxes is not None:
        for b in r.boxes:
            c = model.names[int(b.cls)]
            counts[c] = counts.get(c, 0) + 1
    preview = cv2.cvtColor(resize_max(r.plot(), PREVIEW_W), cv2.COLOR_BGR2RGB)  # small preview only
    return preview, counts

def comp_df(counts):
    tot = sum(counts.values())
    return pd.DataFrame(
        [{"Cell type": c, "Count": n, "Percent (%)": round(100 * n / tot, 1)}
         for c, n in sorted(counts.items(), key=lambda kv: -kv[1])])

if files:
    if len(files) > MAX_BATCH:
        st.warning(f"Processing the first {MAX_BATCH} images (free-tier limit). "
                   f"For larger batches, run locally or upgrade the instance.")
        files = files[:MAX_BATCH]

    agg, results, failed = {}, [], []
    prog = st.progress(0.0, text="Analyzing…")
    for i, f in enumerate(files):
        name = f.name if hasattr(f, "name") else f"capture_{i+1}"
        try:
            preview, counts = analyze(f.getvalue())
            if preview is None:
                failed.append(name)
            else:
                results.append((name, preview, counts))
                for c, n in counts.items():
                    agg[c] = agg.get(c, 0) + n
        except Exception as e:
            failed.append(f"{name} ({e})")
        prog.progress((i + 1) / len(files), text=f"Analyzing… {i+1}/{len(files)}")
    prog.empty()

    st.header("Aggregate differential")
    st.caption(f"Combined over {len(results)} image(s).")
    total = sum(agg.values())
    st.metric("Total cells detected", total)
    if total:
        df = comp_df(agg)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.bar_chart(df.set_index("Cell type")["Percent (%)"])
        st.download_button("⬇️ Download aggregate (CSV)", df.to_csv(index=False),
                           "aggregate_composition.csv", "text/csv")
    else:
        st.info("No cells detected across the uploaded images.")
    if failed:
        st.error("Could not process: " + ", ".join(failed))

    st.header("Per-image results")
    for name, preview, counts in results:
        st.subheader(f"{name} — {sum(counts.values())} cells")
        st.image(preview, use_container_width=True)
        if counts:
            st.dataframe(comp_df(counts), hide_index=True, use_container_width=True)
        else:
            st.write("No cells detected.")
        st.divider()
else:
    st.info("Upload one or more field images (or use the camera) to begin.")
