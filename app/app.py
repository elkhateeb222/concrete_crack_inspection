"""
Streamlit demo: Concrete Crack Inspection (classical image processing, no learned model).

- Image source: a CrackForest image (with its ground-truth mask) or an uploaded photo.
- Pipeline switcher: both baselines and Pipelines A, B, C.
- Parameter sliders, starting from configs/pipeline_c.json (the frozen final configuration).
- Every intermediate stage, the error map against the ground truth, stage timings,
  measurements, the PASS / MONITOR / FAIL decision and the lossless RLE ratio.
"""

import glob
import html
import os
import sys

import cv2
import numpy as np
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data import load_image, load_image_from_bytes, load_mask  # noqa: E402
from src.metrics import (  # noqa: E402
    iou,
    dice_coefficient,
    crack_area_percentage,
    run_length_encode,
    compute_compression_ratio,
)
from src.pipeline import (  # noqa: E402
    load_config,
    run_trivial_baseline,
    run_simple_baseline,
    run_pipeline_a,
    run_pipeline_b,
    run_pipeline_c,
)

st.set_page_config(page_title="Crack Inspection · CSE281", page_icon="🧱", layout="wide")

VERDICT_COLORS = {"PASS": "#22c55e", "MONITOR": "#f59e0b", "FAIL": "#ef4444"}

st.markdown("""
<style>
:root { --bg:#0b1120; --card:#111a2e; --line:#1e2a44; --muted:#8a99b5; --text:#e6ecf5;
        --accent:#3b82f6; }
.stApp { background: radial-gradient(1200px 500px at 20% -10%, #13213f 0%, var(--bg) 55%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #0d1526; border-right: 1px solid var(--line); }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3, h4, p, span, label, div { font-family: -apple-system, "Segoe UI", Inter,
    Roboto, Helvetica, Arial, sans-serif; }
.hero { display:flex; justify-content:space-between; align-items:flex-end; gap:24px;
        padding: 6px 0 18px 0; border-bottom: 1px solid var(--line); margin-bottom: 22px; }
.hero h1 { font-size: 2.05rem; font-weight: 750; color: var(--text); margin: 0;
           letter-spacing: -0.02em; }
.hero .sub { color: var(--muted); font-size: 0.95rem; margin-top: 6px; }
.tag { display:inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.75rem;
       font-weight: 600; border: 1px solid var(--line); color: var(--muted);
       background: #0f1830; margin-left: 6px; white-space: nowrap; }
.tag.blue { color: #93c5fd; border-color: #1e3a8a; background: #0f1f45; }
.kpis { display:grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px;
        margin-bottom: 8px; }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
       padding: 16px 18px; }
.kpi .lbl { color: var(--muted); font-size: 0.74rem; text-transform: uppercase;
            letter-spacing: 0.08em; font-weight: 600; }
.kpi .val { color: var(--text); font-size: 1.65rem; font-weight: 700; margin-top: 6px;
            font-variant-numeric: tabular-nums; }
.kpi .hint { color: var(--muted); font-size: 0.78rem; margin-top: 2px; }
.verdict { display:inline-block; margin-top: 8px; padding: 5px 14px; border-radius: 8px;
           font-weight: 800; font-size: 1.15rem; letter-spacing: 0.06em; }
.flow { display:flex; align-items:center; gap: 8px; flex-wrap: wrap; margin: 18px 0 4px 0; }
.step { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
        padding: 8px 12px; color: var(--text); font-size: 0.82rem; }
.step b { color: #93c5fd; margin-right: 6px; }
.step.off { opacity: 0.35; }
.arrow { color: var(--muted); font-size: 0.75rem; }
.stage-lbl { display:flex; justify-content:space-between; color: var(--text);
             font-size: 0.85rem; font-weight: 600; margin: 10px 0 6px 0; }
.stage-lbl .dt { color: var(--muted); font-weight: 500; font-size: 0.75rem;
                 font-family: ui-monospace, Menlo, monospace; }
[data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--line); }
.legend span { display:inline-flex; align-items:center; gap:6px; margin-right: 18px;
               color: var(--muted); font-size: 0.85rem; }
.legend i { width: 12px; height: 12px; border-radius: 3px; display:inline-block; }
.bar { background: #0f1830; border-radius: 6px; height: 10px; overflow: hidden; }
.bar > div { height: 100%; background: linear-gradient(90deg, #2563eb, #60a5fa); }
.row { display:grid; grid-template-columns: 190px 1fr 70px; gap: 12px; align-items:center;
       color: var(--text); font-size: 0.85rem; margin: 9px 0; }
.row .ms { color: var(--muted); text-align:right;
           font-family: ui-monospace, Menlo, monospace; }
.facts { background: var(--card); border: 1px solid var(--line); border-radius: 14px;
         padding: 6px 18px; }
.fact { display:flex; justify-content:space-between; padding: 10px 0;
        border-bottom: 1px solid var(--line); color: var(--text); font-size: 0.9rem; }
.fact:last-child { border-bottom: none; }
.fact span:first-child { color: var(--muted); }
.side-title { color: var(--muted); font-size: 0.72rem; text-transform: uppercase;
              letter-spacing: 0.1em; font-weight: 700; margin: 14px 0 4px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: var(--card); border: 1px solid var(--line);
    border-radius: 10px 10px 0 0; padding: 8px 16px; }
@media (max-width: 1100px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""", unsafe_allow_html=True)


def stage_label(title: str, dtype: str):
    st.markdown(f'<div class="stage-lbl"><span>{title}</span><span class="dt">{dtype}</span>'
                f'</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar: input
st.sidebar.markdown("### Crack Inspection")
st.sidebar.caption("CSE281 · Alamein International University")
st.sidebar.markdown('<div class="side-title">Input image</div>', unsafe_allow_html=True)

images_dir = os.path.join(BASE_DIR, "data", "raw", "images")
masks_dir = os.path.join(BASE_DIR, "data", "raw", "masks")
available_images = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
if not available_images:
    # Deployed app (Streamlit Cloud): the dataset is not in git, so use the
    # six committed CrackForest samples in app/samples instead.
    images_dir = os.path.join(BASE_DIR, "app", "samples", "images")
    masks_dir = os.path.join(BASE_DIR, "app", "samples", "masks")
    available_images = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))

sample_choice = st.sidebar.radio("Image source", ["Dataset Sample", "Upload Custom Image"],
                                 horizontal=True, label_visibility="collapsed")
raw_img, gt_mask, selected_name = None, None, "custom"

if sample_choice == "Dataset Sample" and available_images:
    image_names = [os.path.basename(p) for p in available_images]
    selected_name = st.sidebar.selectbox("Choose Image File", image_names, index=0)
    raw_img = load_image(os.path.join(images_dir, selected_name), as_gray=True)
    mask_path = os.path.join(masks_dir, f"{os.path.splitext(selected_name)[0]}.png")
    if os.path.exists(mask_path):
        gt_mask = load_mask(mask_path)
elif sample_choice == "Upload Custom Image":
    uploaded_file = st.sidebar.file_uploader(
        "Upload a photo of a concrete surface", type=["jpg", "png", "jpeg", "bmp", "webp"])
    if uploaded_file is not None:
        try:
            # Same loading conventions as src/data.py; large photos are downscaled to 640 px
            raw_img = load_image_from_bytes(uploaded_file.getvalue(), as_gray=True,
                                            max_dim=640)
            selected_name = uploaded_file.name
            st.sidebar.success(
                f"{selected_name} · {raw_img.shape[1]} × {raw_img.shape[0]} px")
        except ValueError as e:
            st.sidebar.error(f"Failed to decode uploaded image: {e}")

# ---------------------------------------------------------------- sidebar: method
st.sidebar.markdown('<div class="side-title">Method</div>', unsafe_allow_html=True)
pipeline_choice = st.sidebar.selectbox(
    "Select Image Processing Pipeline",
    [
        "Pipeline C (Final Advanced Production Pipeline)",
        "Pipeline B (Frequency Restoration + Adaptive Thresh)",
        "Pipeline A (Spatial Enhancement + Otsu)",
        "Simple Baseline (Otsu + 3x3 Opening)",
        "Trivial Baseline (Global Thresh 127)",
    ],
)

final_cfg = load_config("pipeline_c")
st.sidebar.markdown('<div class="side-title">Parameters</div>', unsafe_allow_html=True)
st.sidebar.caption("Defaults = configs/pipeline_c.json (the configuration in the report).")
gamma = st.sidebar.slider("Gamma Correction (Power-law)", 0.3, 2.0,
                          float(final_cfg["gamma"]), 0.05)
d0 = st.sidebar.slider("Butterworth Cutoff D0 (px)", 10.0, 100.0,
                       float(final_cfg["d0"]), 5.0)
block_size = st.sidebar.slider("Adaptive Threshold Block Size", 7, 35,
                               int(final_cfg["block_size"]), step=2)
c_thresh = st.sidebar.slider("Adaptive Constant C", 1.0, 10.0, float(final_cfg["c"]), 0.5)
closing_ksize = st.sidebar.slider("Morphological Closing Kernel Size", 3, 11,
                                  int(final_cfg["closing_ksize"]), step=2)
min_obj_area = st.sidebar.slider("Small Object Filter Area (Pore Removal)", 10, 150,
                                 int(final_cfg["min_object_area"]), 5)

# ---------------------------------------------------------------- header
is_final = (
    "Pipeline C" in pipeline_choice and gamma == final_cfg["gamma"]
    and d0 == final_cfg["d0"] and block_size == final_cfg["block_size"]
    and c_thresh == final_cfg["c"] and closing_ksize == final_cfg["closing_ksize"]
    and min_obj_area == final_cfg["min_object_area"]
)
cfg_tag = ('<span class="tag blue">Final configuration</span>' if is_final
           else '<span class="tag">Custom parameters</span>')
st.markdown(
    f"""<div class="hero"><div>
    <h1>Concrete Crack Inspection</h1>
    <div class="sub">Crack segmentation, measurement and a PASS / MONITOR / FAIL screening
    decision, with classical image processing only.</div></div>
    <div><span class="tag">No machine learning</span>{cfg_tag}
    <span class="tag">{html.escape(selected_name)}</span></div></div>""",
    unsafe_allow_html=True,
)

if raw_img is None:
    st.info("Upload a photograph in the sidebar to start.")
    st.stop()

# ---------------------------------------------------------------- run
config = {"gamma": gamma, "d0": d0, "block_size": block_size, "c": c_thresh,
          "closing_ksize": closing_ksize, "min_object_area": min_obj_area}
if "Pipeline C" in pipeline_choice:
    result = run_pipeline_c(raw_img, config=config)
elif "Pipeline B" in pipeline_choice:
    result = run_pipeline_b(raw_img, config=config)
elif "Pipeline A" in pipeline_choice:
    result = run_pipeline_a(raw_img, config={"gamma": gamma})
elif "Simple Baseline" in pipeline_choice:
    result = run_simple_baseline(raw_img)
else:
    result = run_trivial_baseline(raw_img)

pred_mask = result["pred_mask"]
stages = result["intermediate_images"]
exec_time_ms = result["total_time_ms"]
pred_area_pct = crack_area_percentage(pred_mask)
comp_metrics = compute_compression_ratio(pred_mask, run_length_encode(pred_mask))
calc_iou = iou(gt_mask, pred_mask) if gt_mask is not None else None
calc_dice = dice_coefficient(gt_mask, pred_mask) if gt_mask is not None else None
health = result.get("structural_health")

# ---------------------------------------------------------------- KPI cards
if health:
    verdict = health["decision"]
    vcol = VERDICT_COLORS.get(verdict, "#8a99b5")
    verdict_html = (f'<div class="verdict" style="color:{vcol};background:{vcol}1f;'
                    f'border:1px solid {vcol}66">{verdict}</div>')
else:
    verdict_html = '<div class="val" style="font-size:1.1rem">N/A</div>' \
                   '<div class="hint">only Pipeline C decides</div>'
iou_val = f"{calc_iou:.3f}" if calc_iou is not None else "—"
iou_hint = f"Dice {calc_dice:.3f}" if calc_dice is not None else "no ground-truth mask"
st.markdown(
    f"""<div class="kpis">
    <div class="kpi"><div class="lbl">Structural verdict</div>{verdict_html}</div>
    <div class="kpi"><div class="lbl">IoU vs ground truth</div><div class="val">{iou_val}</div>
      <div class="hint">{iou_hint}</div></div>
    <div class="kpi"><div class="lbl">Crack area</div>
      <div class="val">{pred_area_pct:.2f} %</div>
      <div class="hint">of the image</div></div>
    <div class="kpi"><div class="lbl">Processing time</div>
      <div class="val">{exec_time_ms:.0f} ms</div><div class="hint">whole pipeline</div></div>
    <div class="kpi"><div class="lbl">Lossless RLE</div>
      <div class="val">{comp_metrics['compression_ratio']:.1f}×</div>
      <div class="hint">{comp_metrics['space_savings_percent']:.1f} % smaller</div></div>
    </div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- pipeline flow strip
has = {"gamma": "enhanced" in stages, "freq": "spectrum" in stages,
       "morph": "Pipeline C" in pipeline_choice or "Simple" in pipeline_choice,
       "measure": health is not None}
seg_name = ("Adaptive threshold" if "raw_segmented" in stages
            else "Fixed threshold 127" if "Trivial" in pipeline_choice else "Otsu threshold")
steps = [("1", "Gamma", has["gamma"]), ("2", "Butterworth LPF", has["freq"]),
         ("3", seg_name, True), ("4", "Morphology", has["morph"]),
         ("5", "Measure & decide", has["measure"])]
flow = '<span class="arrow">→</span>'.join(
    f'<div class="step{"" if on else " off"}"><b>{n}</b>{name}</div>' for n, name, on in steps)
st.markdown(f'<div class="flow">{flow}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- tabs
tab1, tab2, tab3 = st.tabs(["Pipeline stages", "Error analysis", "Measurements & timing"])

with tab1:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        stage_label("Input (grayscale)", "uint8 [0, 255]")
        st.image(raw_img, use_container_width=True)
    with c2:
        stage_label("1 · Gamma enhanced", "uint8 [0, 255]")
        if "enhanced" in stages:
            st.image(stages["enhanced"], use_container_width=True)
        else:
            st.info("Not used by this method")
    with c3:
        if "restored" in stages:
            stage_label("2 · Butterworth low-pass", "uint8 [0, 255]")
            st.image(stages["restored"], use_container_width=True)
        elif "spectrum" in stages:
            stage_label("2 · Centred log spectrum", "|F(u,v)|")
            st.image(stages["spectrum"], use_container_width=True)
        else:
            stage_label("2 · Frequency filter", "")
            st.info("Not used by this method")

    c4, c5, c6 = st.columns(3, gap="medium")
    with c4:
        stage_label(f"3 · {seg_name}", "binary {0, 255}")
        if "raw_segmented" in stages:
            st.image(stages["raw_segmented"], use_container_width=True)
        elif "binary" in stages:
            st.image(stages["binary"], use_container_width=True)
        else:
            st.image(pred_mask, use_container_width=True)
    with c5:
        stage_label("4 · Final mask", "binary {0, 255}")
        st.image(pred_mask, use_container_width=True)
    with c6:
        stage_label("Overlay · detected cracks in red", "RGB")
        if "overlay" in result:
            st.image(result["overlay"], use_container_width=True)
        else:
            overlay_default = cv2.cvtColor(raw_img, cv2.COLOR_GRAY2RGB)
            overlay_default[pred_mask > 0] = [239, 68, 68]
            st.image(overlay_default, use_container_width=True)

    if "spectrum" in stages and "restored" in stages:
        with st.expander("Frequency domain: centred log-magnitude spectrum after filtering"):
            st.image(stages["spectrum"], width=480)

with tab2:
    if gt_mask is not None:
        tp = (gt_mask > 0) & (pred_mask > 0)
        fp = (gt_mask == 0) & (pred_mask > 0)
        fn = (gt_mask > 0) & (pred_mask == 0)
        error_map = np.zeros((*raw_img.shape, 3), dtype=np.uint8)
        error_map[tp] = [34, 197, 94]    # green: correct crack pixels
        error_map[fp] = [239, 68, 68]    # red: false crack (pores, texture, shadow)
        error_map[fn] = [59, 130, 246]   # blue: missed crack

        ec1, ec2, ec3 = st.columns(3, gap="medium")
        with ec1:
            stage_label("Ground truth", "manual mask")
            st.image(gt_mask, use_container_width=True)
        with ec2:
            stage_label("Prediction", pipeline_choice.split(" (")[0])
            st.image(pred_mask, use_container_width=True)
        with ec3:
            stage_label("Error map", "TP · FP · FN")
            st.image(error_map, use_container_width=True)
        st.markdown(
            f"""<div class="legend">
            <span><i style="background:#22c55e"></i>Correct (TP) {tp.sum():,} px</span>
            <span><i style="background:#ef4444"></i>False crack (FP) {fp.sum():,} px</span>
            <span><i style="background:#3b82f6"></i>Missed crack (FN) {fn.sum():,} px</span>
            <span>IoU {calc_iou:.3f} · Dice {calc_dice:.3f}</span></div>""",
            unsafe_allow_html=True,
        )
    else:
        st.info("No ground-truth mask for an uploaded photo: "
                "the error map needs a reference.")

with tab3:
    tc1, tc2 = st.columns([1.2, 1], gap="large")
    with tc1:
        st.markdown("#### Time per stage")
        timings = result.get("stage_timings_ms", {})
        longest = max(timings.values()) if timings else 1.0
        rows = "".join(
            f'<div class="row"><span>{html.escape(k.replace("_", " "))}</span>'
            f'<div class="bar"><div style="width:{100 * v / longest:.0f}%"></div></div>'
            f'<span class="ms">{v:.1f} ms</span></div>'
            for k, v in timings.items())
        st.markdown(rows + f'<div class="row"><b>Total</b><span></span>'
                    f'<span class="ms"><b>{exec_time_ms:.1f} ms</b></span></div>',
                    unsafe_allow_html=True)
    with tc2:
        st.markdown("#### Assessment")
        if health:
            facts = [
                ("Decision", health["decision"]),
                ("Condition", health["severity"]),
                ("Crack components", f"{health['num_crack_components']}"),
                ("Longest component", f"{health['max_crack_length_px']} px"),
                ("Crack area", f"{pred_area_pct:.2f} %"),
                ("Recommended action", health["recommended_action"]),
            ]
            st.markdown('<div class="facts">' + "".join(
                f'<div class="fact"><span>{a}</span><span>{html.escape(str(b))}</span></div>'
                for a, b in facts) + "</div>", unsafe_allow_html=True)
            st.caption("Rule: PASS < 0.20 % area · MONITOR 0.20–1.20 % and longest "
                       "component < 200 px · otherwise FAIL.")
        else:
            st.info("This method gives a mask only; the decision belongs to Pipeline C.")
