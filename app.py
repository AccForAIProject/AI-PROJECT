
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# PUTRAJAYA URBAN GREEN INTELLIGENCE
# ============================================================

st.set_page_config(
    page_title="Putrajaya | Urban Green Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "DeepEarthMY_Putrajaya_Dataset"
BASELINE_DIR = BASE_DIR / "member3_unet"
TUNED_DIR = BASE_DIR / "Member4_Technical"
PREDICTIONS_DIR = BASE_DIR / "member4_final_predictions"

CLASS_NAMES = {
    0: "Vegetation / Green space",
    1: "Water bodies",
    2: "Roads / Impervious surfaces",
    3: "Buildings",
    4: "Bare soil",
}

PALETTE = {
    0: "#228B22",
    1: "#2878DC",
    2: "#858585",
    3: "#DC3C3C",
    4: "#BE9155",
    255: "#222A2A",
}

RAW_TO_TARGET = {
    1: 255,
    2: 3,
    3: 2,
    4: 1,
    5: 4,
    6: 0,
    7: 0,
}

SPLITS = ["train", "validation", "test"]

EXPECTED = {
    "train": 1392,
    "validation": 304,
    "test": 304,
}



# ============================================================
# ============================================================
# CUSTOMISABLE COLOUR PALETTE
# Light/Dark appearance is controlled by Streamlit Settings.
# ============================================================

THEMES = {
    "Forest Green": {
        "accent": "#78B83F", "accent_soft": "#D8EDC2",
        "hero1": "#174B35", "hero2": "#0E2B21",
        "plot_grid": "#D5E0D7", "plot_text": "#263A2D",
    },
    "Emerald & Ivory": {
        "accent": "#A9853E", "accent_soft": "#F1E5C9",
        "hero1": "#17634B", "hero2": "#123B30",
        "plot_grid": "#DCDDD3", "plot_text": "#2B382F",
    },
    "Ocean Teal": {
        "accent": "#159E96", "accent_soft": "#C8EFEB",
        "hero1": "#12616A", "hero2": "#143746",
        "plot_grid": "#D2E2E5", "plot_text": "#243A42",
    },
    "Sage & Stone": {
        "accent": "#718B63", "accent_soft": "#DDE7D5",
        "hero1": "#586F52", "hero2": "#35483B",
        "plot_grid": "#DADFD4", "plot_text": "#303C31",
    },
    "Midnight Green": {
        "accent": "#B9874C", "accent_soft": "#F0DFC6",
        "hero1": "#244B3B", "hero2": "#172B24",
        "plot_grid": "#D8DED9", "plot_text": "#28372F",
    },
}

if "dashboard_theme" not in st.session_state:
    st.session_state.dashboard_theme = "Forest Green"

st.sidebar.markdown("### Dashboard appearance")
selected_theme_name = st.sidebar.selectbox(
    "Colour palette",
    list(THEMES.keys()),
    key="dashboard_theme",
)
THEME = THEMES[selected_theme_name]

# ============================================================
# DESIGN
# ============================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {{
  --accent: {THEME["accent"]};
  --accent-soft: {THEME["accent_soft"]};
  --hero1: {THEME["hero1"]};
  --hero2: {THEME["hero2"]};
  --plot-grid: {THEME["plot_grid"]};
  --plot-text: {THEME["plot_text"]};
  /* Use Streamlit's native theme variables so Settings > Theme controls
     all foregrounds, surfaces and contrast consistently. */
  --app-bg: var(--background-color);
  --app-surface: var(--secondary-background-color);
  --app-text: var(--text-color);
  --app-primary: var(--primary-color);
}}

html, body, [class*="css"] {{
  font-family: 'DM Sans', sans-serif;
}}
.stApp {{
  background: var(--app-bg);
  color: var(--app-text);
}}
.block-container {{
  padding-top: 1.5rem;
  padding-bottom: 3rem;
  max-width: 1600px;
}}
[data-testid="stSidebar"] {{
  background: var(--app-surface);
  border-right: 1px solid color-mix(in srgb, var(--app-text) 16%, transparent);
}}
[data-testid="stSidebar"] * {{
  color: var(--app-text);
}}
[data-testid="stMetric"] {{
  background: var(--app-surface);
  border: 1px solid color-mix(in srgb, var(--app-text) 16%, transparent);
  padding: 17px 18px;
  border-radius: 16px;
  box-shadow: 0 5px 18px rgba(0,0,0,.06);
}}
[data-testid="stMetricLabel"] {{ color: var(--app-text) !important; opacity: .72; }}
[data-testid="stMetricValue"] {{
  color: var(--app-text) !important;
  font-family: Manrope, sans-serif;
  font-weight: 800;
}}
h1, h2, h3, h4 {{
  font-family: Manrope, sans-serif;
  color: var(--app-text);
  letter-spacing: -.025em;
}}
p, label, .stMarkdown, [data-testid="stCaptionContainer"] {{
  color: var(--app-text);
}}
[data-testid="stCaptionContainer"] p {{ opacity: .72; }}
.hero {{
  padding: 30px 32px;
  border: 1px solid color-mix(in srgb, var(--accent) 55%, transparent);
  border-radius: 22px;
  background: linear-gradient(115deg, var(--hero1), var(--hero2));
  margin-bottom: 22px;
  box-shadow: 0 12px 32px rgba(0,0,0,.12);
}}
.hero-content {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}}
.hero-kicker, .section-kicker {{
  color: var(--accent-soft);
  text-transform: uppercase;
  letter-spacing: .15em;
  font-size: 11px;
  font-weight: 700;
}}
.hero-title {{
  color: #FFFFFF !important;
  font-family: Manrope, sans-serif;
  font-size: clamp(27px, 3vw, 36px);
  font-weight: 800;
  margin: 8px 0 6px;
}}
.hero p {{ color: #F0F7F2 !important; margin: 0; max-width: 850px; }}
.group-label {{
  color: #FFFFFF;
  border: 1px solid var(--accent-soft);
  background: rgba(255,255,255,.10);
  padding: 9px 14px;
  border-radius: 10px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .12em;
  white-space: nowrap;
}}
.panel {{
  background: var(--app-surface);
  border: 1px solid color-mix(in srgb, var(--app-text) 14%, transparent);
  border-radius: 17px;
  padding: 19px 20px;
  margin: 8px 0 15px;
  box-shadow: 0 5px 18px rgba(0,0,0,.05);
}}
.small-muted {{ color: var(--app-text); opacity: .72; font-size: 13px; }}
div[data-testid="stTabs"] button {{
  font-weight: 700;
  border-radius: 10px 10px 0 0;
}}
div[data-testid="stTabs"] button[aria-selected="true"] {{
  color: var(--accent) !important;
  border-bottom-color: var(--accent) !important;
}}
.stButton button, .stDownloadButton button {{
  border-radius: 10px;
  border: 1px solid var(--accent);
  font-weight: 700;
}}
/* Static, non-editable tables: theme-aware and visually integrated. */
[data-testid="stTable"] {{
  border: 1px solid color-mix(in srgb, var(--app-text) 16%, transparent);
  border-radius: 14px;
  overflow: hidden;
  background: var(--app-surface);
}}
[data-testid="stTable"] table {{
  border-collapse: separate !important;
  border-spacing: 0 !important;
  width: 100%;
}}
[data-testid="stTable"] thead th {{
  background: color-mix(in srgb, var(--accent) 16%, var(--app-surface)) !important;
  color: var(--app-text) !important;
  font-weight: 700 !important;
  border-bottom: 1px solid color-mix(in srgb, var(--app-text) 18%, transparent) !important;
}}
[data-testid="stTable"] tbody td {{
  color: var(--app-text) !important;
  border-bottom: 1px solid color-mix(in srgb, var(--app-text) 10%, transparent) !important;
}}
[data-testid="stTable"] tbody tr:nth-child(even) td {{
  background: color-mix(in srgb, var(--accent) 5%, var(--app-surface)) !important;
}}
hr {{ border-color: color-mix(in srgb, var(--app-text) 18%, transparent); }}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def image_files(folder):
    if not folder or not folder.exists():
        return {}

    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    return {
        p.stem: p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    }


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def read_ids(path):
    arr = np.asarray(Image.open(path))

    if arr.ndim == 3:
        arr = arr[:, :, 0]

    return arr.astype(np.uint8)


def raw_to_target(arr):
    out = np.full(arr.shape, 255, dtype=np.uint8)

    for raw_id, target_id in RAW_TO_TARGET.items():
        out[arr == raw_id] = target_id

    return out


def get_ground_truth(mask_path, is_corrected):
    arr = read_ids(mask_path)

    if is_corrected:
        return arr

    return raw_to_target(arr)


def colorize(ids):
    rgb = np.zeros((*ids.shape, 3), dtype=np.uint8)
    rgb[:] = (25, 34, 31)

    for class_id, hex_color in PALETTE.items():
        if class_id == 255:
            continue

        color = tuple(
            int(hex_color[i:i + 2], 16)
            for i in (1, 3, 5)
        )

        rgb[ids == class_id] = color

    rgb[ids == 255] = (35, 43, 40)

    return rgb


def pct_table(ids):
    valid = ids != 255
    denominator = int(valid.sum())

    rows = []

    for class_id, class_name in CLASS_NAMES.items():
        count = int(np.sum((ids == class_id) & valid))

        percentage = (
            100 * count / denominator
            if denominator else 0
        )

        rows.append({
            "Class": class_name,
            "Pixels": count,
            "Coverage (%)": percentage
        })

    return pd.DataFrame(rows), denominator


def scan_split(root, split):
    image_dir = root / split / "images"
    raw_mask_dir = root / split / "masks"

    images = image_files(image_dir)
    raw_masks = image_files(raw_mask_dir)

    corrected_dir = (
        BASELINE_DIR / "corrected_masks" / split
    )

    corrected_masks = image_files(corrected_dir)

    rows = []

    for stem, image_path in sorted(images.items()):
        mask_path = (
            corrected_masks.get(stem)
            or raw_masks.get(stem)
        )

        if mask_path:
            rows.append((
                stem,
                image_path,
                mask_path,
                stem in corrected_masks
            ))

    return (
        rows,
        len(images),
        len(raw_masks),
        len(corrected_masks)
    )


def chart_bar(df, title):
    fig = px.bar(
        df,
        x="Class",
        y="Coverage (%)",
        color="Class",
        color_discrete_map={
            name: PALETTE[class_id]
            for class_id, name in CLASS_NAMES.items()
        },
        text_auto=".1f"
    )

    fig.update_layout(
        title=title,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=THEME["plot_text"],
        margin=dict(l=8, r=8, t=48, b=8),
        yaxis=dict(
            gridcolor=THEME["plot_grid"],
            title="Coverage (%)"
        ),
        xaxis=dict(
            title=None,
            tickangle=-18
        )
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    return fig


def chart_donut(df, title):
    fig = go.Figure(
        go.Pie(
            labels=df["Class"],
            values=df["Coverage (%)"],
            hole=.64,
            marker=dict(
                colors=[
                    PALETTE[class_id]
                    for class_id in CLASS_NAMES
                ]
            ),
            textinfo="percent",
            hovertemplate="%{label}<br>%{percent}<extra></extra>"
        )
    )

    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        font_color=THEME["plot_text"],
        margin=dict(l=8, r=8, t=48, b=8),
        legend=dict(orientation="h", y=-.12)
    )

    return fig


def show_image_if_exists(path, caption):
    if path.exists():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## 🌿 Urban Green Intelligence")
st.sidebar.caption("Putrajaya · Sponge City Planning")
st.sidebar.markdown("---")
st.sidebar.markdown("**Project dashboard**")
st.sidebar.caption(
    "Explore land-cover segmentation, coverage statistics "
    "and model evaluation."
)


# ============================================================
# HERO
# ============================================================

st.markdown("""
<div class="hero">
<div class="hero-content">
<div>
<div class="hero-kicker">
PUTRAJAYA · SPONGE CITY PLANNING · GEOSPATIAL AI
</div>
<div class="hero-title">Urban Green Intelligence</div>
<p>
AI-based urban land-cover segmentation,
spatial coverage analysis and decision support
for Sponge City planning.
</p>
</div>
<div class="group-label">GROUP 1</div>
</div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# DATASET INVENTORY
# ============================================================

if not DATASET_DIR.exists():
    st.error(
        "Dataset folder not found. Ensure that "
        "DeepEarthMY_Putrajaya_Dataset is included "
        "in the project directory."
    )
    st.stop()

inventory = {}

for split_name in SPLITS:
    inventory[split_name] = scan_split(
        DATASET_DIR,
        split_name
    )

total_pairs = sum(
    len(inventory[s][0])
    for s in SPLITS
)

cols = st.columns(4)

cols[0].metric("Matched image–mask pairs", f"{total_pairs:,}")
cols[1].metric("Training pairs", f"{len(inventory['train'][0]):,}")
cols[2].metric("Validation pairs", f"{len(inventory['validation'][0]):,}")
cols[3].metric("Testing pairs", f"{len(inventory['test'][0]):,}")

st.caption(
    "Each pair consists of one image patch and its corresponding reference mask."
)


# ============================================================
# TABS
# ============================================================

(
    tab_overview,
    tab_explorer,
    tab_ai,
    tab_coverage,
    tab_model
) = st.tabs([
    "Overview",
    "Dataset explorer",
    "AI segmentation",
    "Coverage analysis",
    "Model performance"
])


# ============================================================
# 1. OVERVIEW
# ============================================================

with tab_overview:

    st.markdown(
        '<div class="section-kicker">PROJECT OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.subheader("From satellite imagery to planning evidence")

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="panel">
        <b>01 · Dataset</b>
        <p class="small-muted">
        Explore satellite image patches and reference
        land-cover annotations.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
        <b>02 · AI segmentation</b>
        <p class="small-muted">
        Compare U-Net predictions with reference
        annotations and satellite imagery.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="panel">
        <b>03 · Coverage insights</b>
        <p class="small-muted">
        Assess land-cover composition for urban
        green-space and Sponge City planning.
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Dataset availability")

    inventory_df = pd.DataFrame([
        {
            "Split": split_name.title(),
            "Matched pairs": len(inventory[split_name][0]),
            "Expected pairs": EXPECTED[split_name],
            "Image files": inventory[split_name][1],
            "Raw mask files": inventory[split_name][2],
            "Corrected masks found": inventory[split_name][3]
        }
        for split_name in SPLITS
    ])

    st.table(
        inventory_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Land-cover classification")

    legend_cols = st.columns(5)

    for index, (class_id, class_name) in enumerate(CLASS_NAMES.items()):
        legend_cols[index].markdown(
            f"""
            <span style="
            display:inline-block;
            width:11px;
            height:11px;
            border-radius:3px;
            background:{PALETTE[class_id]};
            "></span> **{class_name}**
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 2. DATASET EXPLORER
# ============================================================

with tab_explorer:

    st.subheader("Dataset explorer")

    split = st.selectbox(
        "Dataset split",
        SPLITS,
        index=0,
        key="explore_split"
    )

    rows = inventory[split][0]

    if not rows:
        st.warning(f"No matched image-mask pairs found in {split}.")

    else:
        patch_names = [row[0] for row in rows]

        selected_patch = st.selectbox(
            "Image patch",
            patch_names,
            key=f"patch_{split}"
        )

        _, image_path, mask_path, is_corrected = next(
            row for row in rows if row[0] == selected_patch
        )

        ground_truth = get_ground_truth(
            mask_path,
            is_corrected
        )

        left, right = st.columns(2)

        with left:
            st.image(
                read_rgb(image_path),
                caption="Original satellite image",
                use_container_width=True
            )

        with right:
            st.image(
                colorize(ground_truth),
                caption="Ground-truth annotation",
                use_container_width=True
            )

        st.markdown("#### Annotation legend")

        legend_cols = st.columns(5)

        for index, (class_id, class_name) in enumerate(CLASS_NAMES.items()):
            legend_cols[index].markdown(
                f"""
                <span style="
                display:inline-block;
                width:10px;
                height:10px;
                border-radius:3px;
                background:{PALETTE[class_id]};
                "></span> {class_name}
                """,
                unsafe_allow_html=True
            )

        df, valid_pixels = pct_table(ground_truth)

        st.markdown("#### Selected patch composition")

        left, right = st.columns([1.2, 1])

        with left:
            st.plotly_chart(
                chart_bar(df, "Ground-truth class coverage"),
                use_container_width=True
            )

        with right:
            st.plotly_chart(
                chart_donut(df, "Class share"),
                use_container_width=True
            )

        st.table(
            df.style.format({
                "Pixels": "{:,.0f}",
                "Coverage (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Valid labelled pixels: {valid_pixels:,}. "
            "Pixels marked 255 are excluded."
        )


# ============================================================
# 3. AI SEGMENTATION
# ============================================================

with tab_ai:

    st.subheader("AI segmentation comparison")

    st.caption(
        "Compare model predictions with the original satellite "
        "image and reference annotation."
    )

    split_ai = st.selectbox(
        "Dataset split",
        ["validation", "test"],
        index=0,
        key="ai_split"
    )

    model_choice = st.radio(
        "Prediction source",
        ["Tuned model", "Baseline model"],
        horizontal=True,
        key="prediction_model"
    )

    if model_choice == "Tuned model":
        prediction_dir = (
            PREDICTIONS_DIR / split_ai / "class_ids"
        )
        source_label = "Tuned U-Net model"

    else:
        prediction_dir = (
            BASELINE_DIR / "predictions" / split_ai / "class_ids"
        )
        source_label = "Baseline U-Net model"

    prediction_files = image_files(prediction_dir)
    rows = inventory[split_ai][0]

    available_patches = [
        row[0] for row in rows
        if row[0] in prediction_files
    ]

    if not prediction_files:
        st.warning(
            f"No {source_label} prediction masks were found "
            f"for the {split_ai} split."
        )

    elif not available_patches:
        st.warning(
            "Prediction files were found, but their filename "
            "stems do not match the dataset patches."
        )

    else:
        selected_patch = st.selectbox(
            "Image patch",
            available_patches,
            key=f"ai_patch_{split_ai}_{model_choice}"
        )

        _, image_path, mask_path, is_corrected = next(
            row for row in rows if row[0] == selected_patch
        )

        ground_truth = get_ground_truth(
            mask_path,
            is_corrected
        )

        prediction = read_ids(
            prediction_files[selected_patch]
        )

        if prediction.shape != ground_truth.shape:
            st.error(
                "Prediction dimensions do not match "
                "the reference annotation."
            )

        elif not np.isin(prediction, [0, 1, 2, 3, 4, 255]).all():
            st.error(
                "Unexpected class IDs found in the selected prediction."
            )

        else:
            c1, c2, c3 = st.columns(3)

            c1.image(
                read_rgb(image_path),
                caption="01 · Satellite image",
                use_container_width=True
            )

            c2.image(
                colorize(ground_truth),
                caption="02 · Reference annotation",
                use_container_width=True
            )

            c3.image(
                colorize(prediction),
                caption="03 · Model prediction",
                use_container_width=True
            )

            valid = ground_truth != 255

            if valid.any():
                agreement = float(
                    np.mean(
                        ground_truth[valid] == prediction[valid]
                    ) * 100
                )

                st.metric(
                    "Patch-level pixel agreement",
                    f"{agreement:.2f}%"
                )

                st.caption(
                    "Patch-level agreement over labelled reference pixels; "
                    "this is not the official dataset-level model accuracy."
                )

            prediction_df = pd.DataFrame([
                {
                    "Class": class_name,
                    "Pixels": int(np.sum(prediction == class_id)),
                    "Coverage (%)": (
                        100 * np.sum(prediction == class_id)
                        / prediction.size
                    )
                }
                for class_id, class_name in CLASS_NAMES.items()
            ])

            st.markdown("#### Predicted land-cover composition")
            st.caption(f"Prediction source: {source_label}.")

            left, right = st.columns([1.1, 1])

            with left:
                st.plotly_chart(
                    chart_bar(prediction_df, "Predicted class coverage"),
                    use_container_width=True
                )

            with right:
                st.plotly_chart(
                    chart_donut(prediction_df, "Predicted class share"),
                    use_container_width=True
                )

            st.table(
                prediction_df.style.format({
                    "Pixels": "{:,.0f}",
                    "Coverage (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            if model_choice == "Tuned model" and split_ai == "test":
                st.caption(
                    "Test predictions are displayed for inspection. "
                    "Use the supplied final test metrics for formal evaluation."
                )

            st.caption(
                "Prediction composition uses the predicted mask. "
                "Reference comparisons exclude ignored pixels (ID 255)."
            )


# ============================================================
# 4. COVERAGE ANALYSIS
# ============================================================

with tab_coverage:

    st.subheader("Land-cover coverage analysis")

    st.caption(
        "Coverage is calculated from reference annotation masks. "
        "Pixels labelled 255 are excluded from land-cover percentages."
    )

    split_coverage = st.selectbox(
        "Coverage dataset split",
        SPLITS,
        index=0,
        key="coverage_split"
    )

    rows = inventory[split_coverage][0]

    if not rows:
        st.warning("No matched image-mask pairs available.")

    else:
        class_pixel_totals = {
            class_id: 0 for class_id in CLASS_NAMES
        }

        valid_pixel_total = 0
        fully_excluded_patches = 0
        patches_analysed = 0

        for stem, image_path, mask_path, is_corrected in rows:

            ground_truth = get_ground_truth(
                mask_path,
                is_corrected
            )

            valid = ground_truth != 255
            denominator = int(valid.sum())
            
            if denominator == 0:
                fully_excluded_patches += 1
                continue

            patches_analysed += 1
            valid_pixel_total += denominator

            for class_id in CLASS_NAMES:
                class_pixel_totals[class_id] += int(
                    np.sum(ground_truth == class_id)
                )

        # Dataset and patch counts remain visible even when a split
        # contains no valid labelled pixels.
        count_cols = st.columns(3)

        count_cols[0].metric(
            "Total image patches",
            f"{len(rows):,}"
        )

        count_cols[1].metric(
            "Patches analysed",
            f"{patches_analysed:,}"
        )

        count_cols[2].metric(
            "Fully excluded patches",
            f"{fully_excluded_patches:,}"
        )

        st.metric(
            "Valid labelled pixels",
            f"{valid_pixel_total:,}"
        )

        st.caption(
            "Fully excluded patches contain only pixels labelled 255, "
            "so they are left out of the coverage calculation. Patches "
            "that contain any valid class labels are still analysed."
        )

        if valid_pixel_total == 0:
            st.warning("No valid labelled pixels were found in this split.")
        else:
            coverage_rows = []

            for class_id, class_name in CLASS_NAMES.items():
                pixels = class_pixel_totals[class_id]

                coverage_rows.append({
                    "Class": class_name,
                    "Pixels": pixels,
                    "Coverage (%)": (
                        100 * pixels / valid_pixel_total
                    )
                })

            coverage_df = pd.DataFrame(coverage_rows)

            left, right = st.columns(2)

            with left:
                st.plotly_chart(
                    chart_bar(
                        coverage_df,
                        "Split-wide ground-truth coverage"
                    ),
                    use_container_width=True
                )

            with right:
                st.plotly_chart(
                    chart_donut(
                        coverage_df,
                        "Land-cover composition"
                    ),
                    use_container_width=True
                )

            st.table(
                coverage_df.style.format({
                    "Pixels": "{:,.0f}",
                    "Coverage (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            csv_data = coverage_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download split coverage CSV",
                csv_data,
                file_name=(
                    f"putrajaya_{split_coverage}"
                    "_ground_truth_coverage.csv"
                ),
                mime="text/csv"
            )

            st.caption(
                "Coverage is aggregated from total class pixels "
                "across the split, not the average of patch percentages."
            )



# ============================================================

# 5. MODEL PERFORMANCE
# ============================================================

with tab_model:

    st.subheader("Model performance")
    st.markdown("### Final tuned U-Net evaluation")

    metrics_path = (
        TUNED_DIR / "05_Final_test" / "metrics.csv"
    )

    classes_path = (
        TUNED_DIR / "05_Final_test" / "classes.csv"
    )

    if metrics_path.exists():

        final_metrics = pd.read_csv(
            metrics_path
        ).iloc[0]

        metric_columns = st.columns(5)

        metric_definitions = [
            ("mIoU", "mIoU"),
            ("Precision", "Precision"),
            ("Recall", "Recall"),
            ("F1-score", "F1"),
            ("Pixel accuracy", "PixelAccuracy"),
        ]

        for column, (label, key) in zip(
            metric_columns,
            metric_definitions
        ):
            column.metric(
                label,
                f"{float(final_metrics[key]) * 100:.2f}%"
            )

        st.caption(
            "Final test metrics from the supplied tuned U-Net evaluation."
        )

        if classes_path.exists():

            class_metrics = pd.read_csv(classes_path)

            class_metrics = class_metrics.rename(
                columns={
                    "Unnamed: 0": "Land-cover class",
                    "F1": "F1-score"
                }
            )

            class_metrics = class_metrics.loc[
                :,
                ~class_metrics.columns.str.startswith("Unnamed:")
            ]

            st.markdown("#### Per-class test performance")

            st.table(
                class_metrics.style.format({
                    "IoU": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-score": "{:.2%}",
                    "Truth": "{:,.0f}",
                    "Predicted": "{:,.0f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Class-level scores are reported as supplied "
                "in the final test evaluation."
            )

        left, right = st.columns(2)

        with left:
            show_image_if_exists(
                TUNED_DIR / "05_Final_test" / "matrix.png",
                "Test confusion matrix — pixel counts"
            )

        with right:
            show_image_if_exists(
                TUNED_DIR / "05_Final_test" / "matrix_percent.png",
                "Test confusion matrix — percentages"
            )

        show_image_if_exists(
            TUNED_DIR / "05_Final_test" / "errors.png",
            "Class-level error analysis"
        )

        show_image_if_exists(
            TUNED_DIR / "04_Training_validation" / "curves.png",
            "Training and validation curves"
        )

        validation_path = (
            TUNED_DIR
            / "04_Training_validation"
            / "validation.csv"
        )

        if validation_path.exists():

            validation_runs = pd.read_csv(validation_path)

            st.markdown("#### Training experiment comparison")

            st.table(
                validation_runs.style.format({
                    "train_ce": "{:.4f}",
                    "val_ce": "{:.4f}",
                    "mIoU": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1": "{:.2%}",
                    "PixelAccuracy": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.warning(
            "Final evaluation metrics file not found. "
            "Ensure Member4_Technical is included in the project."
        )


    # --------------------------------------------------------
    # BASELINE MODEL
    # --------------------------------------------------------

    st.markdown("---")
    st.markdown("### Baseline U-Net model")

    summary_path = (
        BASELINE_DIR
        / "runs"
        / "corrected_initial"
        / "training_summary.json"
    )

    if summary_path.exists():

        with open(
            summary_path,
            "r",
            encoding="utf-8"
        ) as file:
            summary = json.load(file)

        a, b, c, d = st.columns(4)

        a.metric(
            "Completed epochs",
            summary.get("completed_epochs", "—")
        )

        b.metric(
            "Best epoch",
            summary.get("best_epoch", "—")
        )

        c.metric(
            "Best validation loss",
            f"{summary.get('best_validation_loss', 0):.4f}"
        )

        d.metric(
            "Model parameters",
            f"{summary.get('parameters', 0):,}"
        )

        observed_ids = set(
            summary.get("observed_predicted_ids", [])
        )

        baseline_rows = []

        for class_id, class_name in CLASS_NAMES.items():

            baseline_rows.append({
                "Class ID": class_id,
                "Land-cover class": class_name,
                "Observed in validation predictions": (
                    "Observed"
                    if class_id in observed_ids
                    else "Not observed"
                )
            })

        st.markdown(
            "#### Classes observed in baseline validation predictions"
        )

        st.table(
            pd.DataFrame(baseline_rows),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.caption(
            "Baseline training summary is not available "
            "in the expected project location."
        )


    # --------------------------------------------------------
    # METHODOLOGY NOTES
    # --------------------------------------------------------

    with st.expander("Class mapping and methodology notes"):

        st.write(
            "The five target classes are vegetation / green "
            "space (0), water bodies (1), roads / impervious "
            "surfaces (2), buildings (3), and bare soil (4)."
        )

        st.write(
            "Pixels labelled 255 represent mixed-background areas that "
            "are excluded from ground-truth coverage calculations and "
            "pixel-level comparisons. A patch is counted as fully excluded "
            "only when all its pixels are labelled 255."
        )

        st.write(
            "Ground-truth coverage is calculated from reference "
            "annotation masks. Model-predicted coverage is "
            "presented separately in the AI segmentation section."
        )
