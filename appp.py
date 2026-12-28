from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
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
# HELPER FUNCTIONS
# ============================================================

def html_table(data):
    if isinstance(data, pd.DataFrame):
        table = data.to_html(index=False, border=0)
    else:
        table = data.hide(axis="index").to_html()

    st.html(f'<div class="dash-table">{table}</div>')


def style_chart(fig):
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)"
    )

    if T:
        fig.update_layout(
            font_color=T[4],
            title_font_color=T[4],
            legend_font_color=T[4]
        )
        fig.update_xaxes(tickfont_color=T[4])
        fig.update_yaxes(tickfont_color=T[4], title_font_color=T[4])

    return fig


def shares(ids):
    """Green and impervious (roads + buildings) percentages of the labelled classes."""
    total = max(int(np.isin(ids, list(CLASS_NAMES)).sum()), 1)
    return (
        100 * int((ids == 0).sum()) / total,
        100 * int(np.isin(ids, [2, 3]).sum()) / total,
    )


@st.cache_data(show_spinner="Comparing areas...")
def patch_table():
    rows = []
    for split_name in ["validation", "test"]:
        images = image_files(DATASET_DIR / split_name / "images")
        predictions = image_files(PREDICTIONS_DIR / split_name / "class_ids")
        for stem in sorted(set(images) & set(predictions)):
            area, x, y = stem.rsplit("_", 2)
            ids = read_ids(predictions[stem])
            green, hard = shares(ids)
            rows.append({
                "Area": area, "x": int(x[1:]), "y": int(y[1:]),
                "Green": green, "Impervious": hard,
                "image": str(images[stem]), "prediction": str(predictions[stem]),
            })
    return pd.DataFrame(rows)


@st.cache_resource
def load_model():
    import sys
    import torch
    sys.path.insert(0, str(TUNED_DIR / "01_Code"))
    from unet_pipeline import UNet

    checkpoint = torch.load(
        TUNED_DIR / "03_Models" / "D_portable.pt",
        map_location="cpu", weights_only=True
    )
    model = UNet(checkpoint["base"])
    model.load_state_dict(checkpoint["model_state"])
    return model.eval()


def segment(rgb):
    """Run the tuned U-Net in 256 x 256 tiles."""
    import torch
    model = load_model()
    height, width = rgb.shape[:2]
    padded = np.pad(
        rgb, ((0, -height % 256), (0, -width % 256), (0, 0)), mode="edge"
    )
    out = np.zeros(padded.shape[:2], dtype=np.uint8)

    for y in range(0, padded.shape[0], 256):
        for x in range(0, padded.shape[1], 256):
            tile = padded[y:y + 256, x:x + 256].astype(np.float32) / 255
            tensor = torch.from_numpy(tile.transpose(2, 0, 1).copy())[None]
            with torch.inference_mode():
                out[y:y + 256, x:x + 256] = model(tensor).argmax(1)[0].numpy()

    return out[:height, :width]


def headline(green, hard, green_limit, hard_limit):
    a, b = st.columns(2)
    a.metric("Green space", f"{green:.1f}%")
    b.metric("Impervious (roads + buildings)", f"{hard:.1f}%")

    if green < green_limit:
        st.warning(f"Low green space: below your {green_limit}% limit.")
    if hard > hard_limit:
        st.error(f"High impervious cover: above your {hard_limit}% limit.")
    if green >= green_limit and hard <= hard_limit:
        st.success("Within both limits.")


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
        margin=dict(l=8, r=8, t=48, b=8),
        yaxis=dict(
            gridcolor="rgba(128,128,128,.25)",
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

    return style_chart(fig)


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
        margin=dict(l=8, r=8, t=48, b=8),
        legend=dict(orientation="h", y=-.12)
    )

    return style_chart(fig)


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
# DESIGN
# ============================================================

# page, sidebar, card, border, text, accent
THEMES = {
    "Match light/dark menu": None,
    "Emerald": ("#0b1a15", "#0f261e", "#143127", "#2c5644", "#ecf8f0", "#6fdc9c"),
    "Ocean": ("#0a1724", "#0e2134", "#132b42", "#284a6b", "#eaf4fd", "#62baf5"),
    "Sand": ("#faf6ee", "#f1e9da", "#fffdf8", "#d8cbb2", "#33291b", "#8a5a12"),
    "Lavender": ("#f7f5fd", "#ece8fa", "#ffffff", "#cfc6ec", "#282243", "#5b45b8"),
}

theme_name = st.sidebar.selectbox("Design style", list(THEMES), key="design_style")
T = THEMES[theme_name]

if T:
    page, side, card, line, text, accent = T
else:
    # Inherit Streamlit's own colours, so the ⋮ menu light/dark switch works instantly
    page = side = None
    card = "color-mix(in srgb, currentColor 4%, transparent)"
    line = "color-mix(in srgb, currentColor 16%, transparent)"
    text = "inherit"
    accent = "#2e9e68"

css = f"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, .stApp {{ font-family: 'DM Sans', sans-serif; }}
h1, h2, h3, .hero-title {{ font-family: Manrope, sans-serif; letter-spacing: -.035em; }}
.block-container {{ padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1600px; }}
.hero, .panel, [data-testid="stMetric"], .dash-table {{
    background: {card}; border: 1px solid {line}; border-radius: 15px;
}}
.hero {{ padding: 27px 30px; margin-bottom: 20px; }}
.hero-content {{ display: flex; justify-content: space-between; align-items: center; gap: 20px; flex-wrap: wrap; }}
.hero-kicker, .section-kicker {{ color: {accent}; font-size: 11px; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; }}
.hero-title {{ font-size: 32px; font-weight: 800; margin: 7px 0 5px; }}
.hero p {{ margin: 0; max-width: 850px; opacity: .8; }}
.group-label {{ color: {accent}; border: 1px solid {accent}; padding: 8px 13px; border-radius: 9px; font-size: 12px; font-weight: 700; }}
.panel {{ padding: 17px 19px; margin: 8px 0 15px; }}
.small-muted {{ font-size: 13px; opacity: .75; }}
[data-testid="stMetric"] {{ padding: 17px 18px; }}
.dash-table {{ overflow: auto; max-height: 420px; margin-bottom: 12px; }}
.dash-table table {{ width: 100%; border-collapse: collapse; color: {text}; font-size: 14px; margin: 0; }}
.dash-table th, .dash-table td {{ padding: 10px 14px; text-align: left; border: 0; border-bottom: 1px solid {line}; }}
.dash-table th {{ color: {accent}; font-weight: 700; }}
.dash-table tr:last-child td {{ border-bottom: 0; }}
"""

if T:
    css += f"""
.stApp, [data-testid="stHeader"] {{ background: {page}; color: {text}; }}
[data-testid="stSidebar"] {{ background: {side}; border-right: 1px solid {line}; }}
.stApp :is(h1, h2, h3, h4, p, li, label, summary),
[data-testid="stSidebar"] :is(h1, h2, p, label),
[data-testid="stMetricValue"], [data-testid="stHeader"] button {{ color: {text}; }}
.stApp .hero-kicker, .stApp .section-kicker {{ color: {accent}; }}
[data-baseweb="select"] > div, [data-testid="stSelectbox"] div:has(> input),
[data-baseweb="popover"] ul, [role="listbox"], [role="option"],
.stDownloadButton button, [data-testid="stExpander"] details {{
    background: {card}; color: {text}; border-color: {line};
}}
[data-baseweb="popover"] > div, [role="listbox"] {{ background: {side}; }}
[data-baseweb="select"] *, [data-testid="stSelectbox"] :is(input, svg), [role="option"] * {{ color: {text}; }}
[role="option"]:hover {{ background: {line}; }}
[data-testid="stFileUploaderDropzone"] {{ background: {card}; color: {text}; }}
[data-testid="stFileUploaderDropzone"] :is(span, small, button) {{ color: {text}; }}
[data-testid="stFileUploaderDropzone"] button {{ background: {side}; }}
[data-testid="stTabs"] [aria-selected="true"] p {{ color: {accent}; }}
"""

st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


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
    tab_assess,
    tab_upload,
    tab_overview,
    tab_explorer,
    tab_ai,
    tab_coverage,
    tab_model
) = st.tabs([
    "Area assessment",
    "Upload and segment",
    "Overview",
    "Dataset explorer",
    "AI segmentation",
    "Coverage analysis",
    "Model performance"
])


# ============================================================
# AREA ASSESSMENT
# ============================================================

st.sidebar.markdown("**Alert limits**")
green_limit = st.sidebar.slider("Minimum green space (%)", 0, 100, 30)
hard_limit = st.sidebar.slider("Maximum impervious cover (%)", 0, 100, 50)

with tab_assess:

    st.subheader("Which areas need attention?")
    patches = patch_table()

    if patches.empty:
        st.warning("No tuned model predictions were found.")
    else:
        # Every patch is 256 x 256, so a simple mean is pixel-weighted
        areas = patches.groupby("Area")[["Green", "Impervious"]].mean()
        areas = areas.sort_values("Green")
        flagged = (areas["Green"] < green_limit) | (areas["Impervious"] > hard_limit)

        headline(patches["Green"].mean(), patches["Impervious"].mean(),
                 green_limit, hard_limit)
        st.metric("Areas flagged", f"{int(flagged.sum())} of {len(areas)}")

        ranking = areas.reset_index()
        ranking["Status"] = np.where(flagged.values, "Needs attention", "OK")
        st.markdown("#### Area ranking, least green first")
        html_table(ranking.style.format({"Green": "{:.1f}%", "Impervious": "{:.1f}%"}))

        fig = px.bar(
            ranking, x="Area", y=["Green", "Impervious"], barmode="group",
            color_discrete_sequence=[PALETTE[0], PALETTE[2]],
            labels={"value": "Coverage (%)", "variable": "Cover"}
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

        st.markdown("#### Area map")
        area = st.selectbox("Area (least green first)", list(areas.index))
        tiles = patches[patches["Area"] == area]
        size = (int(tiles["x"].max()) + 256, int(tiles["y"].max()) + 256)
        photo = Image.new("RGB", size, (128, 128, 128))
        cover = photo.copy()

        for tile in tiles.itertuples():
            position = (tile.x, tile.y)
            photo.paste(Image.open(tile.image).convert("RGB"), position)
            coloured = Image.fromarray(colorize(read_ids(tile.prediction)))
            if tile.Green < green_limit or tile.Impervious > hard_limit:
                ImageDraw.Draw(coloured).rectangle(
                    (2, 2, 253, 253), outline=(255, 230, 0), width=5
                )
            cover.paste(coloured, position)

        left, right = st.columns(2)
        left.image(photo, caption="Satellite patches joined", use_container_width=True)
        right.image(cover, caption="Prediction. Yellow boxes break a limit",
                    use_container_width=True)
        st.caption(
            "Based on tuned model predictions for the validation and test images. "
            "Grey means no patch. The model does not currently detect bare soil."
        )


# ============================================================
# UPLOAD AND SEGMENT
# ============================================================

with tab_upload:

    st.subheader("Upload a satellite image")
    uploaded = st.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])

    if uploaded:
        try:
            picture = Image.open(uploaded).convert("RGB")
            if max(picture.size) > 2048:
                picture = picture.crop((0, 0, min(picture.width, 2048),
                                        min(picture.height, 2048)))
                st.info("Large image: only the top-left 2048 x 2048 pixels are used.")
            rgb = np.asarray(picture)
            with st.spinner("Segmenting..."):
                result = segment(rgb)
        except Exception as error:
            st.error(f"Could not segment this image: {error}")
        else:
            left, right = st.columns(2)
            left.image(rgb, caption="Uploaded image", use_container_width=True)
            right.image(colorize(result), caption="Predicted land cover",
                        use_container_width=True)
            headline(*shares(result), green_limit, hard_limit)
            table, _ = pct_table(result)
            st.plotly_chart(chart_bar(table, "Predicted coverage"),
                            use_container_width=True)
            st.download_button(
                "Download results CSV",
                table.to_csv(index=False).encode("utf-8"),
                file_name="segmentation_results.csv", mime="text/csv"
            )
            st.caption(
                "Works best on imagery similar in scale to the training data. "
                "Results for uploads are not checked against reference labels."
            )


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

    html_table(
        inventory_df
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

        html_table(
            df.style.format({
                "Pixels": "{:,.0f}",
                "Coverage (%)": "{:.2f}%"
            })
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

            html_table(
                prediction_df.style.format({
                    "Pixels": "{:,.0f}",
                    "Coverage (%)": "{:.2f}%"
                })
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

            html_table(
                coverage_df.style.format({
                    "Pixels": "{:,.0f}",
                    "Coverage (%)": "{:.2f}%"
                })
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

            html_table(
                class_metrics.style.format({
                    "IoU": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-score": "{:.2%}",
                    "Truth": "{:,.0f}",
                    "Predicted": "{:,.0f}"
                })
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

            html_table(
                validation_runs.style.format({
                    "train_ce": "{:.4f}",
                    "val_ce": "{:.4f}",
                    "mIoU": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1": "{:.2%}",
                    "PixelAccuracy": "{:.2%}"
                })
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

        html_table(
            pd.DataFrame(baseline_rows)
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
