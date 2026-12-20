import random

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from mlxtend.frequent_patterns import fpgrowth, association_rules

import io
import zipfile
import joblib

# =========================================================
# PAGE CONFIGURATION & DESIGN
# =========================================================

st.set_page_config(
    page_title="Course Recommender",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
        color: #172B4D;
    }

    [data-testid="stSidebar"] {
        background-color: #172B4D;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    h1, h2, h3 {
        color: #172B4D;
    }

    .page-header {
        background: linear-gradient(120deg, #172B4D, #315B85);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
    }

    .page-header h1 {
        color: white;
        margin-bottom: 8px;
    }

    .page-header p {
        color: black;
        margin-bottom: 0;
    }

    div.stButton > button {
        background-color: #315B85;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 18px;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: #172B4D;
        color: white;
    }

    div[data-testid="stMetric"] {
        background-color: #172B4D;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E3E8F0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    div[data-testid="stExpander"] {
        background-color: white;
        border-radius: 10px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }

    hr {
        border-color: #DCE3ED;
    }
    
</style>

""", unsafe_allow_html=True)


# =========================================================
# CONSTANTS
# =========================================================

MISSING_SYMBOLS = {
    "", "missing", "n/a", "na", "?", "unknown_category"
}

DEFAULT_NUMERIC_TEXT = ["grade"]
DEFAULT_DROP = ["roles"]

DEFAULT_USER = "userid_DI"
DEFAULT_ITEM = "course_id"

DEFAULT_FLAGS = ["viewed", "explored", "certified"]

ZERO_FILL = [
    "nplay_video", "nchapters", "nevents",
    "ndays_act", "incomplete_flag", "grade"
]

MEDIAN_FILL = ["YoB", "Age"]

RULE_PRESETS = {
    "Relaxed (support 0.001, confidence 0.10, lift > 1.2)": (
        0.001, 0.10, 1.2
    ),
    "Strict (support 0.002, confidence 0.15, lift > 1.5)": (
        0.002, 0.15, 1.5
    ),
}

MODELS = [
    "Collaborative Filtering",
    "Hybrid",
    "Hybrid Weighted",
    "Hybrid Popularity First",
    "Popularity",
    "Association Rules"
]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def meta(d):
    return {
        "dups": int(d.duplicated().sum()),
        "nunique": d.nunique().to_dict()
    }


def update(new_df, msg):
    """Save the new dataframe and rerun the app."""
    
    st.session_state.data = new_df
    st.session_state.meta = meta(new_df)
    st.session_state.msg = msg
    st.session_state.pop("visualizations", None)
    st.session_state.pop("rec_results", None)

    st.rerun()


def text_columns(d):
    return d.select_dtypes(exclude="number").columns.tolist()


def merge(a, b, n):
    return list(dict.fromkeys(list(a) + list(b)))[:n]


def sample(d, n):
    return d.sample(n, random_state=0) if len(d) > n else d


def save_figure(fig, name):
    """Save a chart as PNG in session state."""

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    st.session_state.setdefault(
        "visualizations",
        {}
    )

    st.session_state.visualizations[name] = buffer.getvalue()


def done(fig, insight):

    plt.tight_layout()

    save_figure(
        fig,
        f"chart_{len(st.session_state.get('visualizations', {})) + 1}.png"
    )

    st.pyplot(fig)
    plt.close(fig)

    st.info("Insight: " + insight)

def page_header(title, description):
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# RECOMMENDATION FUNCTIONS
# =========================================================

def rec_rules(given, R, n):

    have, best = set(given), {}

    for a, c, conf, lift, _ in R["rules"]:

        if a <= have:

            for x in c - have:

                b = best.setdefault(x, [conf, lift])

                b[0] = max(b[0], conf)
                b[1] = max(b[1], lift)

    return [
        x for x, _ in sorted(
            best.items(),
            key=lambda t: (t[1][0], t[1][1]),
            reverse=True
        )[:n]
    ]


def rec_weighted(given, R, n):

    have, best = set(given), {}

    for a, c, conf, lift, sup in R["rules"]:

        if a <= have:

            score = (
                0.5 * conf
                + 0.3 * lift / R["max_lift"]
                + 0.2 * sup / R["max_sup"]
            )

            for x in c - have:
                best[x] = max(best.get(x, 0), score)

    return [
        x for x, _ in sorted(
            best.items(),
            key=lambda t: t[1],
            reverse=True
        )[:n]
    ]


def rec_pop(given, R, n):

    have = set(given)

    return [
        x for x in R["pop"].index
        if x not in have
    ][:n]


def rec_cf(given, R, n):

    idx = [
        R["pos"][c]
        for c in given
        if c in R["pos"]
    ]

    s = (
        R["S"][idx].sum(axis=0)
        if idx
        else np.zeros(len(R["items"]))
    )

    s[idx] = -np.inf

    return [
        R["items"][j]
        for j in np.argsort(-s)[:n]
        if s[j] > -np.inf
    ]


def recommend(model, given, R, n):

    if model == "Association Rules":
        return rec_rules(given, R, n)

    if model == "Popularity":
        return rec_pop(given, R, n)

    if model == "Hybrid":
        return merge(
            rec_rules(given, R, n),
            rec_pop(given, R, n),
            n
        )

    if model == "Hybrid Popularity First":
        return merge(
            rec_pop(given, R, n),
            rec_rules(given, R, n),
            n
        )

    if model == "Hybrid Weighted":
        return merge(
            rec_weighted(given, R, n),
            rec_pop(given, R, n),
            n
        )

    return rec_cf(given, R, n)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("# 🎓 Course Recommender")
st.sidebar.caption("Personalized Learning Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "EDA & Visualization",
        "Data Preprocessing",
        "Recommendation Models",
        "Personalized Recommendations",
        "Export & Download"
    ]
)

st.sidebar.divider()


# =========================================================
# GLOBAL DATA UPLOAD
# =========================================================

uploaded = st.sidebar.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx", "xls"]
)

if uploaded is None:

    page_header(
        "Course Recommender 🎓",
        "A personalized course recommendation system."
    )

    st.info(
        "Please upload a CSV file from the sidebar to start using the application."
    )

    st.markdown("""
    ### What can you do?

    - Explore your dataset.
    - Clean and preprocess your data.
    - Analyze patterns and visualize relationships.
    - Train and compare recommendation models.
    - Generate personalized course recommendations.
    - Export your processed data.
    """)

    st.stop()


# =========================================================
# LOAD DATA
# =========================================================

file_id = (uploaded.name, uploaded.size)

if st.session_state.get("file_id") != file_id:

    try:

        if uploaded.name.lower().endswith(".csv"):

            df0 = pd.read_csv(
                uploaded,
                low_memory=False
            )

        elif uploaded.name.lower().endswith((".xlsx", ".xls")):

            df0 = pd.read_excel(uploaded)

        else:

            st.error("Unsupported file format.")
            st.stop()

    except Exception as e:

        st.error(f"An error occurred while loading the file: {e}")
        st.stop()

    st.session_state.original = df0
    st.session_state.data = df0
    st.session_state.meta = meta(df0)
    st.session_state.file_id = file_id

    st.session_state.pop("rec_results", None)


data = st.session_state.data


if "msg" in st.session_state:
    st.sidebar.success(st.session_state.pop("msg"))


if st.sidebar.button("↩ Reset to original data"):

    update(
        st.session_state.original,
        "Data was reset to the original file."
    )


# =========================================================
# 1. DASHBOARD
# =========================================================

if page == "Dashboard":

    page_header(
        "Dashboard",
        "Overview of your dataset and its main statistics."
    )

    data = st.session_state.data

    total_rows = data.shape[0]
    total_columns = data.shape[1]

    numeric_count = len(
        data.select_dtypes(include="number").columns
    )

    categorical_count = len(text_columns(data))

    missing_count = int(data.isnull().sum().sum())

    duplicate_count = st.session_state.meta["dups"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Rows", f"{total_rows:,}")
    c2.metric("Total Columns", total_columns)
    c3.metric("Missing Values", f"{missing_count:,}")
    c4.metric("Duplicate Rows", f"{duplicate_count:,}")

    st.divider()

    st.subheader("Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Numerical Columns", numeric_count)
    c2.metric("Categorical Columns", categorical_count)
    c3.metric(
        "Unique Courses",
        f"{data[DEFAULT_ITEM].nunique():,}"
        if DEFAULT_ITEM in data.columns
        else "N/A"
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.subheader("Data Types")

    dtype_df = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Unique Values": data.nunique().values,
        "Missing Values": data.isnull().sum().values
    })

    st.dataframe(
        dtype_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Key Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            f"The dataset contains {total_rows:,} records "
            f"and {total_columns} columns."
        )

    with col2:
        st.info(
            f"There are {missing_count:,} missing values "
            f"and {duplicate_count:,} duplicate rows."
        )


# =========================================================
# 2. DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    page_header(
        "Data Explorer",
        "Explore your dataset, columns, data types and records."
    )

    data = st.session_state.data

    st.subheader("Dataset Dimensions")

    c1, c2 = st.columns(2)

    c1.metric("Rows", f"{data.shape[0]:,}")
    c2.metric("Columns", data.shape[1])

    st.divider()

    st.subheader("Preview Dataset")

    preview_option = st.radio(
        "Choose preview type",
        ["First Rows", "Last Rows", "Custom Number of Rows"],
        horizontal=True
    )

    if preview_option == "First Rows":

        number = st.slider(
            "Number of rows",
            1,
            min(data.shape[0], 1000),
            5
        )

        st.dataframe(
            data.head(number),
            use_container_width=True
        )

    elif preview_option == "Last Rows":

        number = st.slider(
            "Number of rows",
            1,
            min(data.shape[0], 1000),
            5
        )

        st.dataframe(
            data.tail(number),
            use_container_width=True
        )

    else:

        number = st.slider(
            "Number of rows",
            1,
            min(data.shape[0], 1000),
            10
        )

        st.dataframe(
            data.head(number),
            use_container_width=True
        )

    st.divider()

    st.subheader("Column Information")

    info_df = pd.DataFrame({
        "Column Name": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Non-Null Count": data.notnull().sum().values,
        "Missing Count": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.dataframe(
        info_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Numerical Columns")

    numerical = data.select_dtypes(include="number")

    if not numerical.empty:
        st.dataframe(
            numerical.describe(),
            use_container_width=True
        )
    else:
        st.info("No numerical columns found.")

    st.subheader("Categorical Columns")

    categorical = data.select_dtypes(exclude="number")

    if not categorical.empty:

        st.dataframe(
            categorical.describe(),
            use_container_width=True
        )

    else:
        st.info("No categorical columns found.")


# =========================================================
# 3. DATA CLEANING
# =========================================================

elif page == "Data Cleaning":

    page_header(
        "Data Cleaning",
        "Clean missing values, duplicates, invalid values and inconsistent data."
    )

    data = st.session_state.data

    st.subheader("Cleaning Operations")

    option = st.selectbox(
        "Choose your cleaning operation",
        [
            "Replace missing symbols with NaN",
            "Convert columns to numeric",
            "Remove duplicate rows",
            "Drop columns",
            "Create Age from Year of Birth",
            "Clip numeric values to a range",
            "Handle invalid numeric values",
            "Standardize text (strip + lowercase)",
            "Show unique values of categorical features",
            "Replace values in a column"
        ]
    )

    # -----------------------------------------------------
    # Replace missing symbols
    # -----------------------------------------------------

    if option == "Replace missing symbols with NaN":

        st.write(
            "Symbols treated as missing: blank, missing, n/a, na, ?, unknown_category"
        )

        if st.button("Apply", key="apply_symbols"):

            new = data.copy(deep=False)
            changed = 0

            for c in text_columns(data):

                mask = (
                    data[c]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                    .isin(MISSING_SYMBOLS)
                    .fillna(False)
                    .astype(bool)
                )

                if mask.any():

                    changed += int(mask.sum())
                    new[c] = data[c].mask(mask)

            update(
                new,
                f"{changed} symbols were replaced with NaN."
            )

    # -----------------------------------------------------
    # Convert columns to numeric
    # -----------------------------------------------------

    elif option == "Convert columns to numeric":

        st.caption(
            "Removes everything except digits and '.' then converts to a number."
        )

        default_cols = [
            c for c in DEFAULT_NUMERIC_TEXT
            if c in data.columns
        ]

        cols = st.multiselect(
            "Select columns to convert",
            data.columns.tolist(),
            default=default_cols
        )

        if cols and st.button("Apply", key="apply_numeric"):

            new = data.copy(deep=False)

            for c in cols:

                cleaned = (
                    data[c]
                    .astype("string")
                    .str.replace(r"[^0-9.]", "", regex=True)
                )

                new[c] = pd.to_numeric(
                    cleaned,
                    errors="coerce"
                )

            update(
                new,
                f"{len(cols)} column(s) were converted to numeric."
            )

    # -----------------------------------------------------
    # Remove duplicates
    # -----------------------------------------------------

    elif option == "Remove duplicate rows":

        n_dup = st.session_state.meta["dups"]

        st.metric("Duplicate Rows", n_dup)

        if n_dup > 0 and st.button("Apply", key="apply_dups"):

            update(
                data.drop_duplicates(),
                f"{n_dup} duplicate rows were removed."
            )

    # -----------------------------------------------------
    # Drop columns
    # -----------------------------------------------------

    elif option == "Drop columns":

        default_drop = [
            c for c in DEFAULT_DROP
            if c in data.columns
        ]

        drop_cols = st.multiselect(
            "Select columns to drop",
            data.columns.tolist(),
            default=default_drop
        )

        if drop_cols and st.button("Apply", key="apply_drop"):

            update(
                data.drop(columns=drop_cols),
                f"Dropped columns: {drop_cols}"
            )

    # -----------------------------------------------------
    # Create Age
    # -----------------------------------------------------

    elif option == "Create Age from Year of Birth":

        num_cols = data.select_dtypes(
            include="number"
        ).columns.tolist()

        if num_cols:

            st.caption(
                "Age = reference year - year of birth (the notebook uses 2014)."
            )

            yob = st.selectbox(
                "Year of birth column",
                num_cols,
                index=(
                    num_cols.index("YoB")
                    if "YoB" in num_cols
                    else 0
                )
            )

            year = int(
                st.number_input(
                    "Reference year",
                    value=2014,
                    step=1
                )
            )

            age_name = st.text_input(
                "New column name",
                "Age"
            )

            if age_name.strip() and st.button(
                "Apply",
                key="apply_age"
            ):

                new = data.copy(deep=False)

                new[age_name.strip()] = year - data[yob]

                update(
                    new,
                    f"Column '{age_name.strip()}' was created from '{yob}'."
                )

        else:
            st.info("No numeric columns yet.")

    # -----------------------------------------------------
    # Clip numeric values
    # -----------------------------------------------------

    elif option == "Clip numeric values to a range":

        num_cols = data.select_dtypes(
            include="number"
        ).columns.tolist()

        if num_cols:

            st.caption(
                "Values outside the range are moved to the limit."
            )

            col = st.selectbox(
                "Select numeric column",
                num_cols,
                index=(
                    num_cols.index("grade")
                    if "grade" in num_cols
                    else 0
                )
            )

            col_min = (
                float(data[col].min())
                if data[col].notna().any()
                else 0.0
            )

            col_max = (
                float(data[col].max())
                if data[col].notna().any()
                else 0.0
            )

            low = st.number_input(
                "Minimum value",
                value=col_min,
                key=f"clipmin_{col}"
            )

            high = st.number_input(
                "Maximum value",
                value=1.0 if col == "grade" else col_max,
                key=f"clipmax_{col}"
            )

            n_out = int(
                ((data[col] < low) | (data[col] > high)).sum()
            )

            st.write("Values outside the range:", n_out)

            if st.button("Apply", key="apply_clip"):

                new = data.copy(deep=False)

                new[col] = data[col].clip(
                    lower=low,
                    upper=high
                )

                update(
                    new,
                    f"{n_out} values in '{col}' were clipped to [{low}, {high}]."
                )

        else:
            st.info("No numeric columns yet. Convert columns to numeric first.")

    # -----------------------------------------------------
    # Handle invalid numeric values
    # -----------------------------------------------------

    elif option == "Handle invalid numeric values":

        num_cols = data.select_dtypes(
            include="number"
        ).columns.tolist()

        st.markdown("**Rule 1: Valid range for a column**")

        if num_cols:

            col = st.selectbox(
                "Select numeric column",
                num_cols
            )

            col_min = (
                float(data[col].min())
                if data[col].notna().any()
                else 0.0
            )

            col_max = (
                float(data[col].max())
                if data[col].notna().any()
                else 0.0
            )

            low = st.number_input(
                "Minimum valid value",
                value=col_min,
                key=f"min_{col}"
            )

            high = st.number_input(
                "Maximum valid value",
                value=col_max,
                key=f"max_{col}"
            )

            mask = (
                (data[col] < low)
                | (data[col] > high)
            )

            st.write(
                "Invalid values found:",
                int(mask.sum())
            )

            if st.button(
                "Apply range rule",
                key="apply_range"
            ):

                new = data.copy(deep=False)
                new[col] = data[col].mask(mask)

                update(
                    new,
                    f"{int(mask.sum())} invalid values in '{col}' were set to NaN."
                )

            st.divider()

            st.markdown(
                "**Rule 2: Column A must not be bigger than Column B**"
            )

            a = st.selectbox(
                "Column A",
                num_cols,
                key="rule_a"
            )

            b = st.selectbox(
                "Column B",
                num_cols,
                index=min(1, len(num_cols) - 1),
                key="rule_b"
            )

            mask2 = data[a] > data[b]

            st.write(
                "Rows where A > B:",
                int(mask2.sum())
            )

            if st.button(
                "Apply A <= B rule",
                key="apply_ab"
            ):

                new = data.copy(deep=False)
                new[a] = data[a].mask(mask2)

                update(
                    new,
                    f"{int(mask2.sum())} values in '{a}' were set to NaN."
                )

        else:
            st.info("No numeric columns yet. Convert columns to numeric first.")

    # -----------------------------------------------------
    # Standardize text
    # -----------------------------------------------------

    elif option == "Standardize text (strip + lowercase)":

        t_cols = text_columns(data)

        st.caption(
            "Careful: course_id and userid_DI are names, lowercasing them is usually not needed."
        )

        cols = st.multiselect(
            "Text columns to clean",
            t_cols,
            default=[
                c for c in ["gender", "LoE_DI"]
                if c in t_cols
            ]
        )

        if cols and st.button(
            "Apply",
            key="apply_text"
        ):

            new = data.copy(deep=False)

            for c in cols:
                new[c] = (
                    data[c]
                    .astype("string")
                    .str.strip()
                    .str.lower()
                )

            update(
                new,
                "Text columns were stripped and converted to lowercase."
            )

    # -----------------------------------------------------
    # Unique values
    # -----------------------------------------------------

    elif option == "Show unique values of categorical features":

        for c in text_columns(data):

            uniques = data[c].unique()

            if len(uniques) > 30:

                st.write(
                    f"**{c}**: {len(uniques)} unique values "
                    f"(first 10) {list(uniques[:10])}"
                )

            else:

                st.write(
                    f"**{c}**: {list(uniques)}"
                )

            st.divider()

    # -----------------------------------------------------
    # Replace values
    # -----------------------------------------------------

    elif option == "Replace values in a column":

        st.caption(
            "Example: in gender replace 'm' with 'male', then 'f' with 'female'."
        )

        t_cols = text_columns(data)

        if t_cols:

            col = st.selectbox(
                "Select column",
                t_cols
            )

            st.write(
                "Current unique values:",
                list(data[col].unique()[:30])
            )

            old = st.text_input(
                "Values to replace (comma separated)",
                "m"
            )

            newval = st.text_input(
                "Replace with",
                "male"
            )

            if st.button(
                "Apply",
                key="apply_replace"
            ):

                old_list = [
                    x.strip()
                    for x in old.split(",")
                    if x.strip()
                ]

                new = data.copy(deep=False)

                new[col] = data[col].replace(
                    old_list,
                    newval
                )

                update(
                    new,
                    f"Replaced {old_list} with '{newval}' in '{col}'."
                )

        else:
            st.info("No text columns.")

    # =====================================================
    # MISSING VALUES
    # =====================================================

    st.divider()

    st.subheader("Handle Missing Values")

    data = st.session_state.data

    missing = data.isnull().sum()
    missing = missing[missing > 0]

    if st.checkbox("Show Missing Values"):

        if missing.empty:

            st.write("No missing values.")

        else:

            st.dataframe(
                pd.DataFrame({
                    "Missing": missing,
                    "Missing %": (
                        missing / len(data) * 100
                    ).round(2)
                }),
                use_container_width=True
            )

    if missing.empty:

        st.success("No missing values in the data.")

    else:

        col = st.selectbox(
            "Select Column to treat missing values",
            missing.index.tolist()
        )

        is_num = pd.api.types.is_numeric_dtype(data[col])

        strategies = []

        if is_num:
            strategies += [
                "Replace with Mean",
                "Replace with Median"
            ]

        strategies += [
            "Replace with Mode",
            "Replace with Constant value",
            "Drop rows with missing values in this column"
        ]

        strategy = st.selectbox(
            "Select Missing Values Strategy",
            strategies
        )

        value = None

        if strategy == "Replace with Mean":

            value = data[col].mean()

            st.write(
                "Mean value of column is:",
                round(value, 3)
            )

        elif strategy == "Replace with Median":

            value = data[col].median()

            st.write(
                "Median value of column is:",
                round(value, 3)
            )

        elif strategy == "Replace with Mode":

            value = data[col].mode()[0]

            st.write(
                "Mode value of column is:",
                value
            )

        elif strategy == "Replace with Constant value":

            raw = st.text_input(
                "Constant value",
                "0" if is_num else "Unknown"
            )

            value = raw

            if is_num:

                try:
                    value = float(raw)

                except ValueError:

                    st.error(
                        "This column is numeric, please type a number."
                    )

                    st.stop()

        if st.button(
            "Apply",
            key="apply_missing"
        ):

            if strategy.startswith("Drop"):

                new = data.dropna(subset=[col])

            else:

                new = data.copy(deep=False)

                new[col] = data[col].fillna(value)

            update(
                new,
                f"Missing values in '{col}' were handled using: {strategy}."
            )

        st.divider()

        st.markdown("**Quick Options for All Columns**")

        n_rows_nan = int(
            data.isnull().any(axis=1).sum()
        )

        c1, c2, c3 = st.columns(3)

        if c1.button(
            "Fill like the notebook",
            key="fill_nb"
        ):

            new = data.copy(deep=False)

            for c in new.columns:

                if not data[c].isnull().any():
                    continue

                if c in ZERO_FILL:

                    new[c] = data[c].fillna(0)

                elif c in MEDIAN_FILL:

                    new[c] = data[c].fillna(
                        data[c].median()
                    )

                elif not pd.api.types.is_numeric_dtype(data[c]):

                    new[c] = (
                        data[c]
                        .astype("object")
                        .fillna("Unknown")
                    )

            update(
                new,
                "Filled like the notebook (activity/grade = 0, YoB/Age = median, text = 'Unknown')."
            )

        if c2.button(
            "Fill ALL (numeric = median, text = Unknown)",
            key="fill_all"
        ):

            new = data.copy(deep=False)

            for c in new.columns:

                if pd.api.types.is_numeric_dtype(data[c]):

                    new[c] = data[c].fillna(
                        data[c].median()
                    )

                else:

                    new[c] = (
                        data[c]
                        .astype("object")
                        .fillna("Unknown")
                    )

            update(
                new,
                "All missing values were filled (numeric: median, text: 'Unknown')."
            )

        if c3.button(
            f"Drop rows with NaN ({n_rows_nan} rows)",
            key="drop_nan"
        ):

            update(
                data.dropna(),
                f"{n_rows_nan} rows with NaN were dropped."
            )


# =========================================================
# 4. EDA & VISUALIZATION
# =========================================================

elif page == "EDA & Visualization":

    page_header(
        "EDA & Visualization",
        "Explore distributions, relationships, trends and patterns."
    )

    data = st.session_state.data

    st.subheader("Descriptive Statistics")

    st.dataframe(
        data.describe(include="all").T,
        use_container_width=True
    )

    st.divider()

    nun = st.session_state.meta["nunique"]

    num_cols = data.select_dtypes(
        include="number"
    ).columns.tolist()

    vnum = [
        c for c in num_cols
        if nun.get(c, 0) > 1
    ]

    group_cols = [
        c for c in data.columns
        if 1 < nun.get(c, 99) <= 50
    ]

    low_card = [
        c for c in data.columns
        if 1 < nun.get(c, 99) <= 15
    ]

    CHARTS = [
        "Histogram",
        "Bar Chart",
        "Pie Chart",
        "Box Plot",
        "Scatter Plot",
        "Line Chart",
        "Correlation Heatmap",
        "Count Plot",
        "Rates by category (engagement)"
    ]

    # -----------------------------------------------------
    # Interactive filters
    # -----------------------------------------------------

    st.subheader("Interactive Filters")

    view = data

    with st.expander("Filter your data"):

        fcols = st.multiselect(
            "Filter by columns",
            [
                c for c in data.columns
                if nun.get(c, 99) <= 50 or c in vnum
            ],
            key="viz_filter_cols"
        )

        mask = pd.Series(
            True,
            index=data.index
        )

        for c in fcols:

            if c in vnum and nun.get(c, 0) > 15:

                lo = float(data[c].min())
                hi = float(data[c].max())

                if lo < hi:

                    r = st.slider(
                        c,
                        lo,
                        hi,
                        (lo, hi),
                        key=f"flt_{c}"
                    )

                    if r != (lo, hi):
                        mask &= data[c].between(
                            r[0],
                            r[1]
                        )

            else:

                opts = sorted(
                    data[c].dropna().unique().tolist(),
                    key=str
                )

                sel = st.multiselect(
                    c,
                    opts,
                    default=opts,
                    key=f"flt_{c}"
                )

                if len(sel) < len(opts):
                    mask &= data[c].isin(sel)

        if not mask.all():
            view = data[mask]

    st.caption(
        f"Rows in the charts: {len(view):,} of {len(data):,}"
    )

    st.divider()

    kind = st.selectbox(
        "Visualization Type",
        CHARTS,
        key="viz_kind"
    )

    # -----------------------------------------------------
    # Histogram
    # -----------------------------------------------------

    if view.empty:

        st.warning("The filters removed every row.")

    elif kind == "Histogram":

        if vnum:

            c = st.selectbox(
                "Numeric column",
                vnum,
                key="h_col"
            )

            bins = st.slider(
                "Number of bins",
                5,
                100,
                30,
                key="h_bins"
            )

            s = view[c].dropna()

            fig, ax = plt.subplots()

            sns.histplot(
                s,
                bins=bins,
                ax=ax
            )

            ax.set_title(f"Distribution of {c}")
            ax.set_xlabel(c)
            ax.set_ylabel("Number of rows")

            skew = s.skew()

            shape = (
                "right-skewed (a few very high values)"
                if skew > 0.5
                else "left-skewed (a few very low values)"
                if skew < -0.5
                else "roughly symmetric"
            )

            done(
                fig,
                f"{c} has mean {s.mean():,.2f} and median "
                f"{s.median():,.2f}; the distribution is {shape}."
            )

        else:
            st.info("No numeric columns yet.")

    # -----------------------------------------------------
    # Bar Chart
    # -----------------------------------------------------

    elif kind == "Bar Chart":

        cat = st.selectbox(
            "Category column",
            group_cols or data.columns.tolist(),
            key="b_cat"
        )

        val = st.selectbox(
            "Value",
            ["Count of rows"] + vnum,
            key="b_val"
        )

        top = st.slider(
            "Show top",
            3,
            30,
            10,
            key="b_top"
        )

        s = (
            view[cat].value_counts()
            if val == "Count of rows"
            else view.groupby(cat)[val].mean()
        )

        s = s.sort_values(
            ascending=False
        ).head(top)

        fig, ax = plt.subplots()

        ax.barh(
            s.index.astype(str)[::-1],
            s.values[::-1]
        )

        label = (
            "Number of rows"
            if val == "Count of rows"
            else f"Average {val}"
        )

        ax.set_title(
            f"{label} by {cat} (top {len(s)})"
        )

        ax.set_xlabel(label)
        ax.set_ylabel(cat)

        low = s.iloc[-1]

        ratio = (
            f", {s.iloc[0] / low:.1f}x the lowest shown ('{s.index[-1]}')"
            if len(s) > 1 and low
            else ""
        )

        done(
            fig,
            f"'{s.index[0]}' has the highest {label.lower()} "
            f"({s.iloc[0]:,.2f}){ratio}."
        )

    # -----------------------------------------------------
    # Pie Chart
    # -----------------------------------------------------

    elif kind == "Pie Chart":

        c = st.selectbox(
            "Column (15 or fewer unique values)",
            low_card or group_cols or data.columns.tolist(),
            key="p_col"
        )

        counts = view[c].value_counts()

        if len(counts) > 8:

            counts = pd.concat([
                counts.head(7),
                pd.Series({
                    "Other": counts.iloc[7:].sum()
                })
            ])

        fig, ax = plt.subplots()

        ax.pie(
            counts,
            labels=counts.index.astype(str),
            autopct="%1.1f%%"
        )

        ax.set_title(f"Share of rows by {c}")

        done(
            fig,
            f"'{counts.index[0]}' is the largest group with "
            f"{counts.iloc[0] / counts.sum():.1%} of the rows."
        )

    # -----------------------------------------------------
    # Box Plot
    # -----------------------------------------------------

    elif kind == "Box Plot":

        if vnum:

            y = st.selectbox(
                "Numeric column",
                vnum,
                key="bx_y"
            )

            g = st.selectbox(
                "Group by",
                ["None"] + low_card,
                key="bx_g"
            )

            sm = sample(view, 100000)

            fig, ax = plt.subplots()

            if g == "None":

                sns.boxplot(
                    y=sm[y].dropna(),
                    ax=ax
                )

                ax.set_title(f"Box plot of {y}")
                ax.set_ylabel(y)

                q1 = view[y].quantile(0.25)
                q3 = view[y].quantile(0.75)

                out = (
                    (
                        (view[y] < q1 - 1.5 * (q3 - q1))
                        |
                        (view[y] > q3 + 1.5 * (q3 - q1))
                    ).mean()
                )

                done(
                    fig,
                    f"The middle 50% of {y} lies between "
                    f"{q1:,.2f} and {q3:,.2f}; "
                    f"{out:.1%} of the values are outliers."
                )

            else:

                med = (
                    view.groupby(g)[y]
                    .median()
                    .sort_values(ascending=False)
                )

                sns.boxplot(
                    data=sm.assign(**{
                        g: sm[g].astype(str)
                    }),
                    x=g,
                    y=y,
                    order=[str(i) for i in med.index],
                    ax=ax
                )

                ax.set_title(f"{y} by {g}")
                ax.set_xlabel(g)
                ax.set_ylabel(y)

                plt.setp(
                    ax.get_xticklabels(),
                    rotation=45,
                    ha="right"
                )

                done(
                    fig,
                    f"'{med.index[0]}' has the highest median "
                    f"{y} ({med.iloc[0]:,.2f}) and "
                    f"'{med.index[-1]}' the lowest "
                    f"({med.iloc[-1]:,.2f})."
                )

        else:
            st.info("No numeric columns yet.")

    # -----------------------------------------------------
    # Scatter Plot
    # -----------------------------------------------------

    elif kind == "Scatter Plot":

        if len(vnum) >= 2:

            x = st.selectbox(
                "X column",
                vnum,
                key="s_x"
            )

            y = st.selectbox(
                "Y column",
                vnum,
                index=min(1, len(vnum) - 1),
                key="s_y"
            )

            hue = st.selectbox(
                "Color by",
                ["None"] + [
                    c for c in low_card
                    if c not in (x, y)
                ],
                key="s_h"
            )

            npts = st.slider(
                "Max points drawn",
                500,
                50000,
                5000,
                500,
                key="s_n"
            )

            sm = sample(
                view[
                    [x, y] +
                    ([] if hue == "None" else [hue])
                ].dropna(),
                npts
            )

            fig, ax = plt.subplots()

            sns.scatterplot(
                data=sm.assign(
                    **(
                        {}
                        if hue == "None"
                        else {hue: sm[hue].astype(str)}
                    )
                ),
                x=x,
                y=y,
                hue=None if hue == "None" else hue,
                alpha=0.4,
                ax=ax
            )

            ax.set_title(f"{y} vs {x}")
            ax.set_xlabel(x)
            ax.set_ylabel(y)

            r = (
                view[[x, y]].corr().iloc[0, 1]
                if x != y
                else 1.0
            )

            r = 0.0 if pd.isna(r) else r

            strength = (
                "strong"
                if abs(r) >= 0.6
                else "moderate"
                if abs(r) >= 0.3
                else "weak"
            )

            done(
                fig,
                f"Correlation between {x} and {y} is {r:.2f}: "
                f"a {strength} "
                f"{'positive' if r > 0 else 'negative'} "
                f"relationship (showing {len(sm):,} sampled points)."
            )

        else:
            st.info("You need at least 2 numeric columns.")

    # -----------------------------------------------------
    # Line Chart
    # -----------------------------------------------------

    elif kind == "Line Chart":

        x = st.selectbox(
            "X column (date, number or category)",
            data.columns.tolist(),
            index=(
                data.columns.tolist().index("start_time_DI")
                if "start_time_DI" in data.columns
                else 0
            ),
            key="l_x"
        )

        y = st.selectbox(
            "Y value",
            ["Count of rows"] + vnum,
            key="l_y"
        )

        agg = (
            st.selectbox(
                "Aggregation",
                ["Mean", "Sum"],
                key="l_agg"
            )
            if y != "Count of rows"
            else "Count"
        )

        xs = view[x]

        if not pd.api.types.is_numeric_dtype(xs):

            probe = pd.to_datetime(
                xs.dropna().head(2000),
                errors="coerce"
            )

            if len(probe) and probe.notna().mean() >= 0.9:
                xs = pd.to_datetime(
                    xs,
                    errors="coerce"
                )

        if pd.api.types.is_datetime64_any_dtype(xs):

            xs = (
                xs.dt.to_period("M").dt.to_timestamp()
                if (xs.max() - xs.min()).days > 200
                else xs.dt.normalize()
            )

        elif (
            pd.api.types.is_numeric_dtype(xs)
            and xs.nunique() > 100
        ):

            b = pd.cut(xs, 50)

            xs = (
                b.cat.rename_categories([
                    iv.mid
                    for iv in b.cat.categories
                ]).astype(float)
            )

        elif nun.get(x, 99) > 60:

            st.warning(
                "Pick a date column, a numeric column or a column with 60 or fewer unique values."
            )

            xs = None

        if xs is not None:

            tmp = pd.DataFrame({
                "x": xs,
                "y": 1 if y == "Count of rows" else view[y]
            }).dropna(subset=["x"])

            g = (
                tmp.groupby("x")["y"]
                .agg({
                    "Count": "sum",
                    "Mean": "mean",
                    "Sum": "sum"
                }[agg])
                .sort_index()
            )

            fig, ax = plt.subplots()

            ax.plot(
                g.index.astype(str)
                if (
                    not pd.api.types.is_numeric_dtype(g.index)
                    and not pd.api.types.is_datetime64_any_dtype(g.index)
                )
                else g.index,
                g.values,
                marker="o"
            )

            lab = (
                "Number of rows"
                if y == "Count of rows"
                else f"{agg} of {y}"
            )

            ax.set_title(f"{lab} by {x}")
            ax.set_xlabel(x)
            ax.set_ylabel(lab)

            plt.setp(
                ax.get_xticklabels(),
                rotation=45,
                ha="right"
            )

            done(
                fig,
                f"The peak is at {g.idxmax()} ({g.max():,.2f}); "
                f"the last point is {g.iloc[-1]:,.2f} "
                f"compared with {g.iloc[0]:,.2f} at the start."
            )

    # -----------------------------------------------------
    # Correlation Heatmap
    # -----------------------------------------------------

    elif kind == "Correlation Heatmap":

        if len(vnum) >= 2:

            chosen = st.multiselect(
                "Select columns",
                vnum,
                default=vnum[:10],
                key="hm_cols"
            )

            method = st.selectbox(
                "Method",
                ["pearson", "spearman"],
                key="hm_m"
            )

            if len(chosen) >= 2:

                corr = sample(
                    view[chosen],
                    100000
                ).corr(method=method)

                fig, ax = plt.subplots(
                    figsize=(10, 8)
                )

                sns.heatmap(
                    corr,
                    annot=True,
                    fmt=".2f",
                    cmap="coolwarm",
                    vmin=-1,
                    vmax=1,
                    ax=ax
                )

                ax.set_title(
                    f"Correlation heatmap ({method})"
                )

                pairs = (
                    corr.where(
                        np.triu(
                            np.ones(corr.shape, dtype=bool),
                            k=1
                        )
                    )
                    .stack()
                )

                top = pairs.abs().idxmax()

                done(
                    fig,
                    f"The strongest relationship is between "
                    f"{top[0]} and {top[1]} ({pairs[top]:.2f})."
                )

        else:
            st.info("You need at least 2 numeric columns.")

    # -----------------------------------------------------
    # Count Plot
    # -----------------------------------------------------

    elif kind == "Count Plot":

        x = st.selectbox(
            "Column to count",
            group_cols or data.columns.tolist(),
            key="c_x"
        )

        hue = st.selectbox(
            "Split by",
            ["None"] + [
                c for c in low_card
                if c != x
            ],
            key="c_h"
        )

        order = (
            view[x]
            .astype(str)
            .value_counts()
            .head(20)
            .index.tolist()
        )

        sub = view[
            [x] + ([] if hue == "None" else [hue])
        ].astype(str)

        sub = sub[sub[x].isin(order)]

        fig, ax = plt.subplots()

        sns.countplot(
            data=sub,
            y=x,
            hue=None if hue == "None" else hue,
            order=order,
            ax=ax
        )

        ax.set_title(
            f"Number of rows per {x}"
            + (
                ""
                if hue == "None"
                else f" split by {hue}"
            )
        )

        ax.set_xlabel("Number of rows")
        ax.set_ylabel(x)

        share = (
            view[x]
            .astype(str)
            .value_counts(normalize=True)
        )

        done(
            fig,
            f"'{share.index[0]}' is the most frequent value "
            f"of {x} ({share.iloc[0]:.1%} of the rows)."
        )

    # -----------------------------------------------------
    # Engagement rates
    # -----------------------------------------------------

    else:

        rate_def = [
            c for c in DEFAULT_FLAGS
            if c in data.columns
        ]

        g = st.selectbox(
            "Group by",
            group_cols or data.columns.tolist(),
            index=(
                (group_cols or data.columns.tolist()).index(DEFAULT_ITEM)
                if DEFAULT_ITEM in (group_cols or [])
                else 0
            ),
            key="r_g"
        )

        rates = st.multiselect(
            "Rate columns (0/1 columns, shown as %)",
            vnum,
            default=rate_def,
            key="r_cols"
        )

        if rates:

            r = view.groupby(g)[rates].mean() * 100

            r = r.sort_values(
                rates[-1],
                ascending=False
            )

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            r.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(f"Rate (%) by {g}")
            ax.set_xlabel(g)
            ax.set_ylabel("Percentage of rows (%)")

            plt.setp(
                ax.get_xticklabels(),
                rotation=60,
                ha="right"
            )

            done(
                fig,
                f"'{r.index[0]}' has the highest {rates[-1]} "
                f"rate ({r[rates[-1]].iloc[0]:.1f}%) and "
                f"'{r.index[-1]}' the lowest "
                f"({r[rates[-1]].iloc[-1]:.1f}%)."
            )

        else:
            st.info("Select at least one column.")



# =========================================================
# 5. DATA PREPROCESSING
# =========================================================

elif page == "Data Preprocessing":

    page_header(
        "Data Preprocessing",
        "Apply configurable preprocessing operations to prepare your dataset."
    )

    data = st.session_state.data

    # -----------------------------------------------------
    # PREPROCESSING STATUS
    # -----------------------------------------------------

    st.subheader("Preprocessing Status")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Rows",
        f"{len(data):,}"
    )

    c2.metric(
        "Total Features",
        len(data.columns)
    )

    c3.metric(
        "Missing Values",
        f"{int(data.isnull().sum().sum()):,}"
    )

    c4.metric(
        "Duplicate Rows",
        f"{int(data.duplicated().sum()):,}"
    )

    st.divider()

    # -----------------------------------------------------
    # SELECT PREPROCESSING OPERATION
    # -----------------------------------------------------

    st.subheader("Preprocessing Operations")

    operation = st.selectbox(
        "Choose a preprocessing operation",
        [
            "Missing Data Handling",
            "Duplicate Removal",
            "Data Type Conversion",
            "Feature Engineering",
            "Feature Removal"
        ],
        key="preprocessing_operation"
    )

    # =====================================================
    # 1. MISSING DATA HANDLING
    # =====================================================

    if operation == "Missing Data Handling":

        st.write(
            "Choose a column and select how you want to handle its missing values."
        )

        missing_cols = [
            c for c in data.columns
            if data[c].isnull().any()
        ]

        if not missing_cols:

            st.success("No missing values found in the dataset.")

        else:

            col = st.selectbox(
                "Select column",
                missing_cols,
                key="pre_missing_col"
            )

            is_num = pd.api.types.is_numeric_dtype(data[col])

            strategies = (
                [
                    "Replace with Mean",
                    "Replace with Median",
                    "Replace with Mode",
                    "Replace with Constant value",
                    "Drop rows with missing values"
                ]
                if is_num
                else [
                    "Replace with Mode",
                    "Replace with Constant value",
                    "Drop rows with missing values"
                ]
            )

            strategy = st.selectbox(
                "Select missing data handling method",
                strategies,
                key="pre_missing_strategy"
            )

            missing_count = int(data[col].isnull().sum())

            st.info(
                f"Missing values in '{col}': {missing_count:,}"
            )

            value = None

            if strategy == "Replace with Mean":

                value = data[col].mean()

                st.write(
                    f"Mean value: {value:.3f}"
                    if pd.notna(value)
                    else "Mean cannot be calculated."
                )

            elif strategy == "Replace with Median":

                value = data[col].median()

                st.write(
                    f"Median value: {value:.3f}"
                    if pd.notna(value)
                    else "Median cannot be calculated."
                )

            elif strategy == "Replace with Mode":

                modes = data[col].mode(dropna=True)

                if not modes.empty:
                    value = modes.iloc[0]
                    st.write(f"Most frequent value: {value}")
                else:
                    st.warning("No mode is available for this column.")

            elif strategy == "Replace with Constant value":

                raw_value = st.text_input(
                    "Enter replacement value",
                    "0" if is_num else "Unknown",
                    key="pre_missing_constant"
                )

                if is_num:

                    try:
                        value = float(raw_value)

                    except ValueError:
                        st.error("Please enter a valid numeric value.")

                else:
                    value = raw_value

            if st.button(
                "Apply",
                key="pre_apply_missing"
            ):

                if strategy.startswith("Drop"):

                    new = data.dropna(
                        subset=[col]
                    ).copy()

                    update(
                        new,
                        f"{missing_count:,} rows with missing values in '{col}' were removed."
                    )

                elif value is not None and pd.notna(value):

                    new = data.copy()

                    new[col] = data[col].fillna(value)

                    update(
                        new,
                        f"Missing values in '{col}' were handled using {strategy}."
                    )

                else:

                    st.warning(
                        "The selected method could not be applied."
                    )

    # =====================================================
    # 2. DUPLICATE REMOVAL
    # =====================================================

    elif operation == "Duplicate Removal":

        st.write(
            "Remove duplicate rows from your dataset."
        )

        duplicate_type = st.radio(
            "Check duplicates based on",
            [
                "All columns",
                "Selected columns"
            ],
            key="pre_duplicate_type"
        )

        subset = None

        if duplicate_type == "Selected columns":

            subset = st.multiselect(
                "Select columns to check",
                data.columns.tolist(),
                key="pre_duplicate_cols"
            )

        keep = st.selectbox(
            "Which duplicate row should be kept?",
            [
                "First",
                "Last"
            ],
            key="pre_duplicate_keep"
        )

        keep_value = (
            "first"
            if keep == "First"
            else "last"
        )

        if duplicate_type == "All columns":

            duplicate_count = int(
                data.duplicated().sum()
            )

        elif subset:

            duplicate_count = int(
                data.duplicated(subset=subset).sum()
            )

        else:

            duplicate_count = 0

        st.metric(
            "Duplicate Rows Found",
            f"{duplicate_count:,}"
        )

        if duplicate_type == "Selected columns" and not subset:

            st.info("Select at least one column.")

        elif duplicate_count == 0:

            st.success("No duplicate rows found.")

        elif st.button(
            "Apply",
            key="pre_apply_duplicates"
        ):

            new = data.drop_duplicates(
                subset=subset,
                keep=keep_value
            ).copy()

            removed = len(data) - len(new)

            update(
                new,
                f"{removed:,} duplicate rows were removed."
            )

    # =====================================================
    # 3. DATA TYPE CONVERSION
    # =====================================================

    elif operation == "Data Type Conversion":

        st.write(
            "Convert a column into the required data type."
        )

        col = st.selectbox(
            "Select column",
            data.columns.tolist(),
            key="pre_dtype_col"
        )

        st.write(
            f"Current data type: **{data[col].dtype}**"
        )

        target_type = st.selectbox(
            "Convert to",
            [
                "Numeric",
                "Text",
                "Date"
            ],
            key="pre_target_type"
        )

        if target_type == "Numeric":

            st.caption(
                "Values that cannot be converted will become missing values."
            )

        elif target_type == "Date":

            st.caption(
                "Values that cannot be recognized as dates will become missing values."
            )

        if st.button(
            "Apply",
            key="pre_apply_dtype"
        ):

            new = data.copy()

            try:

                if target_type == "Numeric":

                    new[col] = pd.to_numeric(
                        data[col],
                        errors="coerce"
                    )

                elif target_type == "Text":

                    new[col] = data[col].astype("string")

                elif target_type == "Date":

                    new[col] = pd.to_datetime(
                        data[col],
                        errors="coerce"
                    )

                update(
                    new,
                    f"Column '{col}' was converted to {target_type}."
                )

            except Exception as e:

                st.error(
                    f"Conversion failed: {e}"
                )

    # =====================================================
    # 4. FEATURE ENGINEERING
    # =====================================================

    elif operation == "Feature Engineering":

        st.write(
            "Create new features using existing columns."
        )

        engineering_type = st.selectbox(
            "Choose feature engineering method",
            [
                "Create Age from Year of Birth",
                "Combine Two Numerical Features"
            ],
            key="pre_feature_method"
        )

        num_cols = data.select_dtypes(
            include="number"
        ).columns.tolist()

        if engineering_type == "Create Age from Year of Birth":

            if not num_cols:

                st.info("No numerical columns found.")

            else:

                yob = st.selectbox(
                    "Year of birth column",
                    num_cols,
                    index=(
                        num_cols.index("YoB")
                        if "YoB" in num_cols
                        else 0
                    ),
                    key="pre_yob"
                )

                reference_year = int(
                    st.number_input(
                        "Reference year",
                        value=2014,
                        step=1,
                        key="pre_reference_year"
                    )
                )

                feature_name = st.text_input(
                    "New feature name",
                    "Age",
                    key="pre_age_name"
                )

                if feature_name.strip() in data.columns:

                    st.warning(
                        "This feature name already exists. Choose another name."
                    )

                elif not feature_name.strip():

                    st.warning("Enter a feature name.")

                elif st.button(
                    "Create Feature",
                    key="pre_create_age"
                ):

                    new = data.copy()

                    new[feature_name.strip()] = (
                        reference_year - data[yob]
                    )

                    update(
                        new,
                        f"Feature '{feature_name.strip()}' was created from '{yob}'."
                    )

        else:

            if len(num_cols) < 2:

                st.info(
                    "You need at least two numerical columns."
                )

            else:

                col1 = st.selectbox(
                    "First numerical column",
                    num_cols,
                    key="pre_feature_col1"
                )

                col2 = st.selectbox(
                    "Second numerical column",
                    num_cols,
                    index=1,
                    key="pre_feature_col2"
                )

                calculation = st.selectbox(
                    "Choose calculation",
                    [
                        "Addition",
                        "Subtraction",
                        "Multiplication",
                        "Division"
                    ],
                    key="pre_feature_calculation"
                )

                feature_name = st.text_input(
                    "New feature name",
                    "New_Feature",
                    key="pre_new_feature_name"
                )

                if feature_name.strip() in data.columns:

                    st.warning(
                        "This feature name already exists. Choose another name."
                    )

                elif not feature_name.strip():

                    st.warning("Enter a feature name.")

                elif st.button(
                    "Create Feature",
                    key="pre_create_feature"
                ):

                    new = data.copy()

                    if calculation == "Addition":

                        result = data[col1] + data[col2]

                    elif calculation == "Subtraction":

                        result = data[col1] - data[col2]

                    elif calculation == "Multiplication":

                        result = data[col1] * data[col2]

                    else:

                        result = data[col1] / data[col2].replace(
                            0,
                            np.nan
                        )

                    new[feature_name.strip()] = result

                    update(
                        new,
                        f"Feature '{feature_name.strip()}' was created using {calculation}."
                    )

    # =====================================================
    # 5. FEATURE REMOVAL
    # =====================================================

    elif operation == "Feature Removal":

        st.write(
            "Select the features you want to remove from the dataset."
        )

        st.caption(
            "The selected columns will be permanently removed from the current dataset."
        )

        features = st.multiselect(
            "Select features to remove",
            data.columns.tolist(),
            key="pre_remove_features"
        )

        if features:

            st.warning(
                f"You selected {len(features)} feature(s) for removal: "
                + ", ".join(features)
            )

            st.write(
                f"Remaining features after removal: {len(data.columns) - len(features)}"
            )

            if st.button(
                "Remove Selected Features",
                key="pre_apply_feature_removal"
            ):

                new = data.drop(
                    columns=features
                ).copy()

                update(
                    new,
                    f"Removed features: {', '.join(features)}."
                )

        else:

            st.info("Select one or more features to remove.")

    # =====================================================
    # CURRENT DATA PREVIEW
    # =====================================================

    st.divider()

    st.subheader("Current Dataset Preview")

    st.write(
        f"{len(data):,} rows × {len(data.columns)} columns"
    )

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.subheader("Current Column Information")

    type_df = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isnull().sum().values,
        "Unique Values": data.nunique().values
    })

    st.dataframe(
        type_df,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 6. RECOMMENDATION MODELS
# =========================================================

elif page == "Recommendation Models":

    page_header(
        "Recommendation Models",
        "Build, evaluate and compare course recommendation models."
    )

    data = st.session_state.data

    cols = data.columns.tolist()

    numeric = data.select_dtypes(
        include="number"
    ).columns.tolist()

    user = st.selectbox(
        "Student column",
        cols,
        index=(
            cols.index(DEFAULT_USER)
            if DEFAULT_USER in cols
            else 0
        )
    )

    item = st.selectbox(
        "Course column",
        cols,
        index=(
            cols.index(DEFAULT_ITEM)
            if DEFAULT_ITEM in cols
            else 0
        )
    )

    flags = st.multiselect(
        "Activity columns for the interaction score "
        "(the highest weight among the true ones wins)",
        numeric,
        default=[
            c for c in DEFAULT_FLAGS
            if c in numeric
        ]
    )

    weights = {}

    if flags:

        wcols = st.columns(len(flags))

        for k, (c, wc) in enumerate(
            zip(flags, wcols)
        ):

            weights[c] = wc.number_input(
                f"Weight: {c}",
                value=float(k + 1),
                key=f"w_{c}"
            )

    # -----------------------------------------------------
    # Check data readiness
    # -----------------------------------------------------

    problems = []

    nun = st.session_state.meta["nunique"]

    if user == item:

        problems.append(
            "Student and course columns must be different."
        )

    if not flags:

        problems.append(
            "Select at least one activity column."
        )

    nan_left = [
        c for c in [user, item] + flags
        if data[c].isnull().any()
    ]

    if nan_left:

        problems.append(
            "These columns still have missing values, handle them first: "
            + ", ".join(nan_left)
        )

    if nun.get(item, 0) > 300:

        problems.append(
            f"The course column has {nun[item]} unique values, "
            "which is too many for this page (max 300)."
        )

    if problems:

        for p in problems:
            st.warning(p)

    else:

        st.divider()

        st.subheader("Evaluation Settings")

        m1, m2, m3 = st.columns(3)

        test_size = m1.slider(
            "Test size",
            0.1,
            0.4,
            0.2,
            0.05
        )

        seed = int(
            m2.number_input(
                "Random state",
                value=42,
                step=1
            )
        )

        topn = int(
            m3.slider(
                "Recommendations per student",
                3,
                10,
                5
            )
        )

        preset = st.selectbox(
            "Association rules settings",
            list(RULE_PRESETS.keys())
        )

        chosen_models = st.multiselect(
            "Models to evaluate",
            MODELS,
            default=MODELS
        )

        st.caption(
            "A hit = the hidden course is inside the top recommendations. "
            "Hybrid models fill the list with popular courses."
        )

        # -------------------------------------------------
        # Build and evaluate
        # -------------------------------------------------

        if chosen_models and st.button(
            "Build and Evaluate",
            key="train_models"
        ):

            with st.spinner("Building models..."):

                sub = data[
                    [user, item] + flags
                ]

                score = np.max(
                    [
                        w * (
                            sub[c].fillna(0).values > 0
                        )
                        for c, w in weights.items()
                    ],
                    axis=0
                )

                rec = pd.DataFrame({
                    "u": sub[user].values,
                    "i": sub[item].astype(str).values,
                    "s": score
                })

                rec = rec[rec["s"] >= 1]

                matrix = rec.pivot_table(
                    index="u",
                    columns="i",
                    values="s",
                    aggfunc="max",
                    fill_value=0
                )

                counts = (
                    matrix > 0
                ).sum(axis=1)

                eligible = counts[
                    counts >= 2
                ].index.to_numpy(dtype=object)

                if matrix.shape[1] < 2 or len(eligible) < 10:

                    st.error(
                        "Not enough data: need 2+ courses "
                        "and 10+ students with 2+ courses."
                    )

                    st.stop()

                train_ids, test_ids = train_test_split(
                    eligible,
                    test_size=test_size,
                    random_state=seed
                )

                train = matrix.loc[train_ids]

                sup, conf, lift = RULE_PRESETS[preset]

                itemsets = fpgrowth(
                    train.astype(bool),
                    min_support=sup,
                    use_colnames=True
                )

                try:

                    try:

                        allr = association_rules(
                            itemsets,
                            metric="confidence",
                            min_threshold=0.1
                        )

                    except TypeError:

                        allr = association_rules(
                            itemsets,
                            num_itemsets=len(train),
                            metric="confidence",
                            min_threshold=0.1
                        )

                    allr = allr[
                        (allr["support"] >= sup)
                        & (allr["confidence"] >= conf)
                        & (allr["lift"] > lift)
                    ]

                except Exception:

                    allr = pd.DataFrame(
                        columns=[
                            "antecedents",
                            "consequents",
                            "support",
                            "confidence",
                            "lift"
                        ]
                    )

                allr = allr.sort_values(
                    ["confidence", "lift"],
                    ascending=False
                )

                items = list(train.columns)

                R = {
                    "items": items,

                    "pos": {
                        c: k
                        for k, c in enumerate(items)
                    },

                    "S": cosine_similarity(train.T),

                    "pop": train.sum(
                        axis=0
                    ).sort_values(ascending=False),

                    "rules": [
                        (
                            set(r.antecedents),
                            set(r.consequents),
                            r.confidence,
                            r.lift,
                            r.support
                        )
                        for r in allr.itertuples()
                    ],

                    "max_lift": (
                        float(allr["lift"].max())
                        if len(allr)
                        else 1.0
                    ),

                    "max_sup": (
                        float(allr["support"].max())
                        if len(allr)
                        else 1.0
                    ),

                    "n_train": len(train_ids)
                }

                random.seed(seed)

                tests = []

                for row in matrix.loc[test_ids].values:

                    cs = matrix.columns[
                        np.flatnonzero(row > 0)
                    ].tolist()

                    hidden = random.choice(cs)

                    tests.append((
                        [
                            c for c in cs
                            if c != hidden
                        ],
                        hidden
                    ))

                rows = {}

                for name in chosen_models:

                    hits = 0
                    total = 0

                    for given, hidden in tests:

                        recs = recommend(
                            name,
                            given,
                            R,
                            topn
                        )

                        total += len(recs)

                        hits += hidden in recs

                    rows[name] = {

                        "Successful Hits": hits,

                        f"Hit Rate@{topn}": (
                            hits / len(tests)
                        ),

                        f"Precision@{topn}": (
                            hits / (len(tests) * topn)
                        ),

                        "Avg Recommendations": (
                            total / len(tests)
                        )
                    }

                st.session_state.rec_results = {

                    "table": pd.DataFrame(
                        rows
                    ).T.sort_values(
                        f"Hit Rate@{topn}",
                        ascending=False
                    ),

                    "R": R,
                    "n_tests": len(tests),
                    "topn": topn,
                    "preset": preset
                }

            st.success("Evaluation finished!")

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    if "rec_results" in st.session_state:

        saved = st.session_state.rec_results

        R = saved["R"]
        table = saved["table"]
        topn = saved["topn"]

        st.divider()

        st.subheader("Model Comparison")

        st.caption(
            f"Students used for training: {R['n_train']:,} | "
            f"Test cases: {saved['n_tests']:,} | "
            f"Rules: {len(R['rules']):,} "
            f"({saved['preset'].split(' (')[0]})"
        )

        st.dataframe(
            table.style.format({
                "Successful Hits": "{:.0f}",
                f"Hit Rate@{topn}": "{:.3f}",
                f"Precision@{topn}": "{:.3f}",
                "Avg Recommendations": "{:.2f}"
            }),
            use_container_width=True
        )

        st.caption(
            "Association Rules alone return few recommendations, "
            "that is why the hybrid models fill the list."
        )

        st.divider()

        st.subheader("Model Details")

        tab_rules, tab_pop, tab_sim = st.tabs([
            "Top Rules",
            "Course Popularity",
            "Course Similarity"
        ])

        with tab_rules:

            if R["rules"]:

                st.dataframe(
                    pd.DataFrame(
                        [
                            (
                                ", ".join(sorted(a)),
                                ", ".join(sorted(c)),
                                s,
                                cf,
                                lf
                            )
                            for a, c, cf, lf, s in R["rules"][:30]
                        ],
                        columns=[
                            "If the student took",
                            "Then recommend",
                            "Support",
                            "Confidence",
                            "Lift"
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True
                )

            else:

                st.info(
                    "No rules found with these settings."
                )

        with tab_pop:

            fig, ax = plt.subplots(
                figsize=(8, 6)
            )

            pop = R["pop"].sort_values()

            ax.barh(
                pop.index,
                pop.values
            )

            ax.set_title(
                "Course Popularity (Training Students)"
            )

            plt.tight_layout()
            
            save_figure(fig, "course_popularity.png")
            st.pyplot(fig)

            plt.close(fig)

        with tab_sim:

            fig, ax = plt.subplots(
                figsize=(9, 7)
            )

            sim_df = pd.DataFrame(
                R["S"],
                index=R["items"],
                columns=R["items"]
            )

            sns.heatmap(
                sim_df,
                cmap="Blues",
                ax=ax
            )
            
            save_figure(fig, "course_similarity.png")
            st.pyplot(fig)

            plt.close(fig)


# =========================================================
# 7. PERSONALIZED RECOMMENDATIONS
# =========================================================

elif page == "Personalized Recommendations":

    page_header(
        "Personalized Recommendations",
        "Get suitable course recommendations based on courses already taken."
    )

    if "rec_results" not in st.session_state:

        st.warning(
            "Please go to Recommendation Models and build the models first."
        )

    else:

        saved = st.session_state.rec_results

        R = saved["R"]
        table = saved["table"]
        topn = saved["topn"]

        st.subheader("Student Profile")

        taken = st.multiselect(
            "Courses the student already took",
            R["items"]
        )

        model_pick = st.selectbox(
            "Choose Recommendation Model",
            table.index.tolist(),
            key="model_pick"
        )

        st.divider()

        if taken:

            st.subheader("Selected Courses")

            st.write(taken)

            out = recommend(
                model_pick,
                taken,
                R,
                topn
            )

            if out:

                st.subheader("Recommended Courses")

                result_df = pd.DataFrame({
                    "Rank": range(1, len(out) + 1),
                    "Recommended Course": out
                })

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "This model has no recommendation for this combination."
                )

        else:

            st.info(
                "Select the courses the student has already taken "
                "to generate recommendations."
            )



# =========================================================
# 8. EXPORT & DOWNLOAD
# =========================================================

elif page == "Export & Download":

    page_header(
        "Export & Download",
        "Export cleaned data, analysis results, reports, visualizations and trained models."
    )

    data = st.session_state.data

    # -----------------------------------------------------
    # 1. CLEANED DATASET
    # -----------------------------------------------------

    st.subheader("1. Cleaned Dataset")

    st.write(
        f"Dataset dimensions: {data.shape[0]:,} rows × {data.shape[1]} columns"
    )

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.download_button(
            "⬇ Download CSV",
            data.to_csv(index=False).encode("utf-8-sig"),
            "cleaned_dataset.csv",
            "text/csv",
            use_container_width=True
        )

    with c2:

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            data.to_excel(
                writer,
                sheet_name="Cleaned Dataset",
                index=False
            )

        st.download_button(
            "⬇ Download Excel",
            excel_buffer.getvalue(),
            "cleaned_dataset.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

    st.divider()

    # -----------------------------------------------------
    # 2. ANALYSIS RESULTS
    # -----------------------------------------------------

    st.subheader("2. Analysis Results")

    descriptive = data.describe(
        include="all"
    ).T

    missing = pd.DataFrame({
        "Missing Values": data.isnull().sum(),
        "Missing Percentage": (
            data.isnull().sum() / len(data) * 100
        ).round(2)
    })

    column_info = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Unique Values": data.nunique().values,
        "Missing Values": data.isnull().sum().values
    })

    st.write("Descriptive Statistics")

    st.dataframe(
        descriptive,
        use_container_width=True
    )

    analysis_buffer = io.BytesIO()

    with pd.ExcelWriter(
        analysis_buffer,
        engine="openpyxl"
    ) as writer:

        descriptive.to_excel(
            writer,
            sheet_name="Descriptive Statistics"
        )

        missing.to_excel(
            writer,
            sheet_name="Missing Values"
        )

        column_info.to_excel(
            writer,
            sheet_name="Column Information",
            index=False
        )

        if "rec_results" in st.session_state:

            st.session_state.rec_results["table"].to_excel(
                writer,
                sheet_name="Model Evaluation"
            )

    st.download_button(
        "⬇ Export Analysis Results (Excel)",
        analysis_buffer.getvalue(),
        "analysis_results.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # 3. ANALYSIS REPORT
    # -----------------------------------------------------

    st.subheader("3. Analysis Report")

    report = f"""
COURSE RECOMMENDER - ANALYSIS REPORT
====================================

DATASET OVERVIEW
----------------
Total Rows: {data.shape[0]:,}
Total Columns: {data.shape[1]}

PREPROCESSING SUMMARY
---------------------
Missing Values: {int(data.isnull().sum().sum()):,}
Duplicate Rows: {int(data.duplicated().sum()):,}
Numerical Columns: {len(data.select_dtypes(include="number").columns)}
Categorical Columns: {len(text_columns(data))}

COLUMN INFORMATION
------------------
{column_info.to_string(index=False)}

DESCRIPTIVE STATISTICS
----------------------
{descriptive.to_string()}

MISSING VALUES SUMMARY
----------------------
{missing.to_string()}
"""

    if "rec_results" in st.session_state:

        saved = st.session_state.rec_results

        report += f"""

MODEL EVALUATION
----------------
Number of Test Cases: {saved['n_tests']}
Recommendations per Student: {saved['topn']}

{saved['table'].to_string()}
"""

    else:

        report += """

MODEL EVALUATION
----------------
No model evaluation results are available.
"""

    st.download_button(
        "⬇ Download Analysis Report",
        report.encode("utf-8"),
        "analysis_report.txt",
        "text/plain",
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------------------
    # 4. VISUALIZATIONS
    # -----------------------------------------------------

    st.subheader("4. Download Visualizations")

    visualizations = st.session_state.get(
        "visualizations",
        {}
    )

    if visualizations:

        st.write(
            f"Available visualizations: {len(visualizations)}"
        )

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(
            zip_buffer,
            "w",
            zipfile.ZIP_DEFLATED
        ) as zip_file:

            for name, image_data in visualizations.items():

                zip_file.writestr(
                    name,
                    image_data
                )

        st.download_button(
            "⬇ Download All Visualizations (ZIP)",
            zip_buffer.getvalue(),
            "visualizations.zip",
            "application/zip",
            use_container_width=True
        )

        for name, image_data in visualizations.items():

            with st.expander(name):

                st.image(
                    image_data,
                    use_container_width=True
                )

                st.download_button(
                    f"Download {name}",
                    image_data,
                    name,
                    "image/png",
                    key=f"download_{name}"
                )

    else:

        st.info(
            "No visualizations available yet. "
            "Create charts in EDA & Visualization or Recommendation Models first."
        )

    st.divider()

    # -----------------------------------------------------
    # 5. MODEL EVALUATION RESULTS
    # -----------------------------------------------------

    st.subheader("5. Model Evaluation Results")

    if "rec_results" in st.session_state:

        saved = st.session_state.rec_results

        table = saved["table"]

        st.dataframe(
            table,
            use_container_width=True
        )

        evaluation_buffer = io.BytesIO()

        with pd.ExcelWriter(
            evaluation_buffer,
            engine="openpyxl"
        ) as writer:

            table.to_excel(
                writer,
                sheet_name="Model Evaluation"
            )

        c1, c2 = st.columns(2)

        with c1:

            st.download_button(
                "⬇ Download Evaluation CSV",
                table.to_csv().encode("utf-8-sig"),
                "model_evaluation.csv",
                "text/csv",
                use_container_width=True
            )

        with c2:

            st.download_button(
                "⬇ Download Evaluation Excel",
                evaluation_buffer.getvalue(),
                "model_evaluation.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

    else:

        st.info(
            "No model evaluation results available yet. "
            "Train the recommendation models first."
        )

    st.divider()

    # -----------------------------------------------------
    # 6. SAVE TRAINED MODELS
    # -----------------------------------------------------

    st.subheader("6. Save Trained Models")

    if "rec_results" in st.session_state:

        saved = st.session_state.rec_results

        model_buffer = io.BytesIO()

        joblib.dump(
            {
                "recommendation_data": saved["R"],
                "evaluation_results": saved["table"],
                "test_cases": saved["n_tests"],
                "top_n": saved["topn"],
                "rule_settings": saved["preset"]
            },
            model_buffer
        )

        st.download_button(
            "⬇ Save Trained Recommendation Models",
            model_buffer.getvalue(),
            "trained_recommendation_models.joblib",
            "application/octet-stream",
            use_container_width=True
        )

        st.caption(
            "The saved file contains the trained recommendation data, "
            "course similarity information, popularity scores, association rules and evaluation results."
        )

    else:

        st.info(
            "Build and evaluate the recommendation models first "
            "to save the trained model data."
        )

# =========================================================
# FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "Course Recommender | Data Mining Project"
)