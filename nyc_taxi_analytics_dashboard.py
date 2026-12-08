import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go


warnings.filterwarnings("ignore")


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

# Main project directory
BASE_DIR = Path(r"G:\new Practice project")

# ONLY RAW DATASET LOCATION
DATASET_FILE = BASE_DIR / "yellow_tripdata.parquet"

# Output directories
PROCESSED_DATA_DIR = BASE_DIR / "dataset" / "processed"

GRAPH_DIR = BASE_DIR / "results" / "graphs"

REPORT_DIR = BASE_DIR / "results" / "reports"


# =====================================================
# CREATE PROJECT DIRECTORIES
# =====================================================

for directory in [
    PROCESSED_DATA_DIR,
    GRAPH_DIR,
    REPORT_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# =====================================================
# DATASET LOADING
# =====================================================

def load_taxi_dataset():

    print("\nLoading NYC Taxi Dataset...")

    print("\nDataset Path:")
    print(DATASET_FILE)

    if not DATASET_FILE.is_file():

        raise FileNotFoundError(
            "\nTaxi dataset not found!\n"
            f"Expected location: {DATASET_FILE}\n"
            "Please place yellow_tripdata.parquet "
            "inside G:\\new Practice project."
        )

    try:

        df = pd.read_parquet(DATASET_FILE)

        if df.empty:

            raise ValueError(
                "The taxi dataset is empty."
            )

        print("\nDataset loaded successfully!")

        print(
            f"Total Records: {len(df):,}"
        )

        print(
            f"Total Features: {len(df.columns)}"
        )

        print(
            f"Memory Usage: "
            f"{df.memory_usage(deep=True).sum() / (1024 ** 2):.2f} MB"
        )

        return df

    except Exception as error:

        raise RuntimeError(
            f"Error loading taxi dataset: {error}"
        ) from error


# =====================================================
# PROFESSIONAL VISUALIZATION CONFIGURATION
# =====================================================

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="viridis"
)

plt.rcParams["figure.figsize"] = (12, 6)

plt.rcParams["figure.dpi"] = 120

plt.rcParams["savefig.dpi"] = 300

plt.rcParams["axes.titleweight"] = "bold"

plt.rcParams["axes.titlesize"] = 16

plt.rcParams["axes.labelsize"] = 12


# =====================================================
# CONSOLE DESIGN
# =====================================================

def print_header(title):

    print("\n")

    print("=" * 75)

    print(f"{title:^75}")

    print("=" * 75)


def print_step(step, total, message):

    print(f"\n[{step}/{total}] {message}")


# =====================================================
# DATA VALIDATION
# =====================================================

def validate_dataset(df):

    print_header("DATASET VALIDATION")

    required_columns = [

        "tpep_pickup_datetime",

        "tpep_dropoff_datetime",

        "trip_distance"

    ]

    missing_columns = [

        col for col in required_columns
        if col not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    print(
        "Required columns validated successfully."
    )

    print("\nDataset Shape:", df.shape)

    print("\nAvailable Columns:")

    print(df.columns.tolist())

    return True


# =====================================================
# DATA QUALITY REPORT
# =====================================================

def data_quality_report(df):

    print_header("DATA QUALITY ANALYSIS")

    print(
        "Total Records:",
        f"{len(df):,}"
    )

    print(
        "Total Features:",
        len(df.columns)
    )

    print(
        "Duplicate Records:",
        f"{df.duplicated().sum():,}"
    )

    print("\nMissing Values:")

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if missing.empty:

        print(
            "No missing values detected."
        )

    else:

        print(missing.to_string())

    # Save data quality report

    quality_report = pd.DataFrame({

        "Column": df.columns,

        "Missing Values": [
            df[col].isnull().sum()
            for col in df.columns
        ],

        "Missing Percentage": [
            df[col].isnull().mean() * 100
            for col in df.columns
        ],

        "Data Type": [
            str(df[col].dtype)
            for col in df.columns
        ]

    })

    quality_report.to_csv(

        REPORT_DIR / "data_quality_report.csv",

        index=False

    )

    print(
        "\nData quality report saved successfully."
    )


# =====================================================
# FEATURE ENGINEERING
# =====================================================

def create_features(df):

    print_header("FEATURE ENGINEERING")

    df = df.copy()

    # -------------------------------------------------
    # 1. DATETIME CONVERSION
    # -------------------------------------------------

    df["tpep_pickup_datetime"] = pd.to_datetime(

        df["tpep_pickup_datetime"],

        errors="coerce"

    )

    df["tpep_dropoff_datetime"] = pd.to_datetime(

        df["tpep_dropoff_datetime"],

        errors="coerce"

    )

    # -------------------------------------------------
    # 2. TRIP DURATION
    # -------------------------------------------------

    df["trip_duration"] = (

        df["tpep_dropoff_datetime"]

        - df["tpep_pickup_datetime"]

    ).dt.total_seconds() / 60

    # -------------------------------------------------
    # 3. TIME-BASED FEATURES
    # -------------------------------------------------

    pickup = df["tpep_pickup_datetime"]

    df["pickup_hour"] = pickup.dt.hour

    df["pickup_day"] = pickup.dt.day

    # Fill invalid timestamps before integer conversion

    df["weekday"] = (

        pickup.dt.dayofweek

        .fillna(-1)

        .astype(int)

    )

    df["month"] = (

        pickup.dt.month

        .fillna(-1)

        .astype(int)

    )

    df["is_weekend"] = (

        df["weekday"] >= 5

    ).astype(int)

    # -------------------------------------------------
    # 4. RUSH-HOUR CLASSIFICATION
    # -------------------------------------------------

    def classify_period(hour):

        if pd.isna(hour):

            return "Unknown"

        if 7 <= hour <= 10:

            return "Morning Rush"

        elif 16 <= hour <= 19:

            return "Evening Rush"

        elif 11 <= hour <= 15:

            return "Afternoon"

        elif 20 <= hour <= 23:

            return "Night"

        return "Early Morning"

    df["traffic_period"] = (

        df["pickup_hour"].apply(classify_period)

    )

    # -------------------------------------------------
    # 5. AVERAGE SPEED
    # -------------------------------------------------

    # Trip distance is in miles.
    # Trip duration is converted into hours.
    # Result is kilometres per hour.

    df["average_speed"] = (

        df["trip_distance"] * 1.60934

    ) / (

        df["trip_duration"] / 60

    )

    print(
        "Feature engineering completed."
    )

    print("\nGenerated Features:")

    print([

        "trip_duration",

        "pickup_hour",

        "pickup_day",

        "weekday",

        "month",

        "is_weekend",

        "traffic_period",

        "average_speed"

    ])

    return df


# =====================================================
# DATA PREPROCESSING
# =====================================================

def preprocess_data():

    print_header(
        "NYC TAXI DATA PREPROCESSING SYSTEM"
    )

    # STEP 1
    print_step(
        1,
        8,
        "Loading Raw Dataset"
    )

    df = load_taxi_dataset()

    original_records = len(df)

    # STEP 2
    print_step(
        2,
        8,
        "Validating Dataset"
    )

    validate_dataset(df)

    # STEP 3
    print_step(
        3,
        8,
        "Removing Duplicate Records"
    )

    df = df.drop_duplicates().copy()

    # STEP 4
    print_step(
        4,
        8,
        "Generating Analytical Features"
    )

    df = create_features(df)

    # STEP 5
    print_step(
        5,
        8,
        "Handling Missing and Invalid Values"
    )

    df = df.replace(

        [np.inf, -np.inf],

        np.nan

    )

    required = [

        "tpep_pickup_datetime",

        "tpep_dropoff_datetime",

        "trip_duration",

        "trip_distance",

        "average_speed"

    ]

    df = df.dropna(

        subset=required

    ).copy()

    # STEP 6
    print_step(
        6,
        8,
        "Filtering Invalid Trips"
    )

    df = df[

        (df["trip_duration"] >= 1) &

        (df["trip_duration"] <= 180) &

        (df["trip_distance"] > 0) &

        (df["trip_distance"] <= 100) &

        (df["average_speed"] > 0) &

        (df["average_speed"] <= 120)

    ].copy()

    if df.empty:

        raise ValueError(
            "No valid taxi records remain after preprocessing. "
            "Check the dataset and filtering conditions."
        )

    # STEP 7
    print_step(
        7,
        8,
        "Generating Final Dataset"
    )

    # STEP 8
    print_step(
        8,
        8,
        "Saving Processed Dataset"
    )

    output_path = (

        PROCESSED_DATA_DIR

        / "clean_taxi_data.parquet"

    )

    df.to_parquet(

        output_path,

        index=False

    )

    # -------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------

    print_header(
        "PREPROCESSING COMPLETED"
    )

    print(
        f"Original Records : {original_records:,}"
    )

    print(
        f"Final Records    : {len(df):,}"
    )

    print(

        f"Removed Records  : "

        f"{original_records - len(df):,}"

    )

    retention = (

        len(df) / original_records * 100

        if original_records else 0

    )

    print(
        f"Retention Rate   : {retention:.2f}%"
    )

    print("\nProcessed Dataset:")

    print(output_path)

    return df


# =====================================================
# 1. HOURLY TAXI DEMAND
# =====================================================

def plot_hourly_demand(df):

    hourly = (

        df.groupby("pickup_hour")

        .size()

        .reindex(range(24), fill_value=0)

    )

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    sns.barplot(

        x=hourly.index,

        y=hourly.values,

        ax=ax

    )

    ax.set_title(

        "NYC TAXI DEMAND BY HOUR",

        fontsize=18,

        fontweight="bold"

    )

    ax.set_xlabel("Pickup Hour")

    ax.set_ylabel("Number of Taxi Trips")

    ax.set_xticks(range(24))

    plt.tight_layout()

    plt.savefig(

        GRAPH_DIR / "01_hourly_taxi_demand.png"

    )

    plt.close()


# =====================================================
# 2. TRIP DURATION DISTRIBUTION
# =====================================================

def plot_trip_duration(df):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    sns.histplot(

        data=df,

        x="trip_duration",

        bins=50,

        kde=True,

        ax=ax

    )

    ax.set_title(

        "TAXI TRIP DURATION DISTRIBUTION",

        fontsize=18,

        fontweight="bold"

    )

    ax.set_xlabel(
        "Trip Duration (Minutes)"
    )

    ax.set_ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(

        GRAPH_DIR / "02_trip_duration.png"

    )

    plt.close()


# =====================================================
# 3. WEEKDAY DEMAND
# =====================================================

def plot_weekday_demand(df):

    weekday_names = [

        "Monday",

        "Tuesday",

        "Wednesday",

        "Thursday",

        "Friday",

        "Saturday",

        "Sunday"

    ]

    weekday = (

        df.groupby("weekday")

        .size()

        .reindex(range(7), fill_value=0)

    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    sns.barplot(

        x=weekday_names,

        y=weekday.values,

        ax=ax

    )

    ax.set_title(

        "WEEKDAY TAXI DEMAND ANALYSIS",

        fontsize=18,

        fontweight="bold"

    )

    ax.set_xlabel("Day of Week")

    ax.set_ylabel("Number of Trips")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(

        GRAPH_DIR / "03_weekday_demand.png"

    )

    plt.close()


# =====================================================
# 4. AVERAGE SPEED DISTRIBUTION
# =====================================================

def plot_speed_distribution(df):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    sns.histplot(

        data=df,

        x="average_speed",

        bins=50,

        kde=True,

        ax=ax

    )

    ax.set_title(

        "TAXI AVERAGE SPEED DISTRIBUTION",

        fontsize=18,

        fontweight="bold"

    )

    ax.set_xlabel(
        "Average Speed (KM/H)"
    )

    ax.set_ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(

        GRAPH_DIR / "04_speed_distribution.png"

    )

    plt.close()


# =====================================================
# 5. RUSH HOUR ANALYSIS
# =====================================================

def plot_rush_hour(df):

    rush = (

        df.groupby("traffic_period")

        .size()

        .reset_index(name="trip_count")

    )

    fig = px.bar(

        rush,

        x="traffic_period",

        y="trip_count",

        color="traffic_period",

        title="NYC TAXI RUSH HOUR ANALYSIS",

        template="plotly_dark",

        text="trip_count"

    )

    fig.update_layout(

        title_x=0.5,

        height=550,

        xaxis_title="Traffic Period",

        yaxis_title="Number of Trips"

    )

    fig.write_html(

        str(
            GRAPH_DIR / "05_rush_hour_analysis.html"
        )

    )


# =====================================================
# 6. DISTANCE VS DURATION
# =====================================================

def plot_distance_duration(df):

    sample = df.sample(

        min(10000, len(df)),

        random_state=42

    )

    fig = px.scatter(

        sample,

        x="trip_distance",

        y="trip_duration",

        color="traffic_period",

        title="TRIP DISTANCE VS TRIP DURATION",

        opacity=0.6,

        template="plotly_dark"

    )

    fig.update_layout(

        title_x=0.5,

        height=600,

        xaxis_title="Trip Distance (Miles)",

        yaxis_title="Trip Duration (Minutes)"

    )

    fig.write_html(

        str(
            GRAPH_DIR / "06_distance_duration.html"
        )

    )


# =====================================================
# 7. CORRELATION HEATMAP
# =====================================================

def plot_correlation(df):

    columns = [

        "trip_distance",

        "trip_duration",

        "average_speed",

        "pickup_hour",

        "weekday",

        "passenger_count"

    ]

    available = [

        col for col in columns

        if col in df.columns

    ]

    # Select numeric columns only

    numeric_df = df[available].select_dtypes(
        include=np.number
    )

    if numeric_df.shape[1] < 2:

        print(
            "Not enough numeric columns for correlation heatmap."
        )

        return

    correlation = numeric_df.corr()

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    sns.heatmap(

        correlation,

        annot=True,

        cmap="coolwarm",

        fmt=".2f",

        linewidths=0.5,

        ax=ax

    )

    ax.set_title(

        "FEATURE CORRELATION HEATMAP",

        fontsize=18,

        fontweight="bold"

    )

    plt.tight_layout()

    plt.savefig(

        GRAPH_DIR / "07_correlation_heatmap.png"

    )

    plt.close()


# =====================================================
# 8. WEEKEND VS WEEKDAY
# =====================================================

def plot_weekend_comparison(df):

    comparison = (

        df.groupby("is_weekend")

        .size()

        .reset_index(name="trip_count")

    )

    comparison["Day Type"] = comparison[
        "is_weekend"
    ].map({

        0: "Weekday",

        1: "Weekend"

    })

    fig = px.pie(

        comparison,

        names="Day Type",

        values="trip_count",

        title="WEEKDAY VS WEEKEND TAXI DEMAND",

        hole=0.45,

        template="plotly_dark"

    )

    fig.update_layout(

        title_x=0.5,

        height=550

    )

    fig.write_html(

        str(
            GRAPH_DIR / "08_weekend_comparison.html"
        )

    )


# =====================================================
# SUMMARY REPORT
# =====================================================

def generate_summary(df):

    print_header(
        "TAXI DATASET ANALYTICAL SUMMARY"
    )

    summary = {

        "Total Trips":

            len(df),

        "Average Trip Distance (Miles)":

            df["trip_distance"].mean(),

        "Average Trip Duration (Minutes)":

            df["trip_duration"].mean(),

        "Average Speed (KM/H)":

            df["average_speed"].mean(),

        "Maximum Trip Distance (Miles)":

            df["trip_distance"].max(),

        "Maximum Trip Duration (Minutes)":

            df["trip_duration"].max(),

        "Peak Pickup Hour":

            int(df["pickup_hour"].mode().iloc[0])

    }

    # Print analytical summary

    for key, value in summary.items():

        if isinstance(
            value,
            (float, np.floating)
        ):

            print(
                f"{key:<40}: {value:.2f}"
            )

        else:

            print(
                f"{key:<40}: {value}"
            )

    # Save summary report

    summary_df = pd.DataFrame(

        list(summary.items()),

        columns=["Metric", "Value"]

    )

    summary_df.to_csv(

        REPORT_DIR / "taxi_analysis_summary.csv",

        index=False

    )

    print(
        "\nSummary report saved successfully."
    )


# =====================================================
# MAIN EXECUTION PIPELINE
# =====================================================

def main():

    print_header(

        "INTELLIGENT TAXI ROUTE OPTIMIZATION USING RL"

    )

    print(
        "NYC TAXI DATA ANALYTICS SYSTEM"
    )

    print("\nProject Directory:")

    print(BASE_DIR)

    print("\nRaw Dataset:")

    print(DATASET_FILE)

    # -------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # -------------------------------------------------

    for directory in [

        PROCESSED_DATA_DIR,

        GRAPH_DIR,

        REPORT_DIR

    ]:

        directory.mkdir(

            parents=True,

            exist_ok=True

        )

    # -------------------------------------------------
    # PREPROCESSING
    # -------------------------------------------------

    df = preprocess_data()

    # -------------------------------------------------
    # DATA QUALITY
    # -------------------------------------------------

    data_quality_report(df)

    # -------------------------------------------------
    # VISUALIZATION
    # -------------------------------------------------

    print_header(
        "GENERATING PROFESSIONAL VISUALIZATIONS"
    )

    visualizations = [

        (
            "Hourly Demand",
            plot_hourly_demand
        ),

        (
            "Trip Duration",
            plot_trip_duration
        ),

        (
            "Weekday Demand",
            plot_weekday_demand
        ),

        (
            "Speed Distribution",
            plot_speed_distribution
        ),

        (
            "Rush Hour Analysis",
            plot_rush_hour
        ),

        (
            "Distance vs Duration",
            plot_distance_duration
        ),

        (
            "Correlation Heatmap",
            plot_correlation
        ),

        (
            "Weekend Comparison",
            plot_weekend_comparison
        )

    ]

    for index, (name, function) in enumerate(

        visualizations,

        start=1

    ):

        print(

            f"\n[{index}/{len(visualizations)}] "

            f"Generating {name}..."

        )

        function(df)

    # -------------------------------------------------
    # ANALYTICAL SUMMARY
    # -------------------------------------------------

    generate_summary(df)

    # -------------------------------------------------
    # FINAL STATUS
    # -------------------------------------------------

    print_header(

        "PROJECT ANALYSIS COMPLETED SUCCESSFULLY"

    )

    print("Raw Dataset:")

    print(DATASET_FILE)

    print("\nProcessed Dataset:")

    print(
        PROCESSED_DATA_DIR / "clean_taxi_data.parquet"
    )

    print("\nVisualization Directory:")

    print(GRAPH_DIR)

    print("\nReport Directory:")

    print(REPORT_DIR)

    print("\nGenerated Reports:")

    print(
        REPORT_DIR / "taxi_analysis_summary.csv"
    )

    print(
        REPORT_DIR / "data_quality_report.csv"
    )

    print("\nAll analytical tasks completed!")

    return df



# ============================================================
# FINAL PROFESSIONAL TAXI ANALYTICS DASHBOARD
# ============================================================

def display_final_dashboard(df):
    """
    Display a scrollable Tkinter dashboard after the complete
    preprocessing, reporting, and visualization pipeline finishes.
    """
    import tkinter as tk
    from tkinter import ttk, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    if df is None or df.empty:
        print("Dataset is empty. Dashboard cannot be displayed.")
        return

    # --------------------------- Theme ---------------------------
    BG = "#F3F6FB"
    NAVY = "#14213D"
    BLUE = "#2563EB"
    TEAL = "#0F9D8A"
    PURPLE = "#7950C8"
    ORANGE = "#E8892D"
    TEXT = "#263449"
    MUTED = "#64748B"
    WHITE = "#FFFFFF"

    root = tk.Tk()
    root.title("NYC Yellow Taxi | Analytics Dashboard")
    root.geometry("1500x960")
    root.minsize(1100, 750)
    root.configure(bg=BG)

    # --------------------------- Header --------------------------
    header = tk.Frame(root, bg=NAVY, height=112)
    header.pack(fill="x")
    header.pack_propagate(False)

    tk.Label(
        header,
        text="NYC TAXI ANALYTICS",
        font=("Segoe UI", 23, "bold"),
        bg=NAVY,
        fg=WHITE
    ).pack(anchor="w", padx=30, pady=(18, 2))

    tk.Label(
        header,
        text="INTELLIGENT TAXI ROUTE OPTIMIZATION  •  DATA INSIGHTS & PERFORMANCE OVERVIEW",
        font=("Segoe UI", 10),
        bg=NAVY,
        fg="#C8D7F0"
    ).pack(anchor="w", padx=32)

    # ----------------------- Scrollable body ---------------------
    outer = tk.Frame(root, bg=BG)
    outer.pack(fill="both", expand=True)

    canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
    scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    body = tk.Frame(canvas, bg=BG)
    window_id = canvas.create_window((0, 0), window=body, anchor="nw")

    def update_scroll_region(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))

    def resize_body(event):
        canvas.itemconfigure(window_id, width=event.width)

    body.bind("<Configure>", update_scroll_region)
    canvas.bind("<Configure>", resize_body)

    # Mouse-wheel scrolling (Windows and Linux)
    def on_mousewheel(event):
        if getattr(event, "delta", 0):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        elif getattr(event, "num", None) == 4:
            canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            canvas.yview_scroll(1, "units")

    root.bind_all("<MouseWheel>", on_mousewheel)
    root.bind_all("<Button-4>", on_mousewheel)
    root.bind_all("<Button-5>", on_mousewheel)

    # ------------------------- Helpers ---------------------------
    def section_title(parent, title, subtitle=None):
        block = tk.Frame(parent, bg=BG)
        block.pack(fill="x", padx=28, pady=(22, 10))
        tk.Label(
            block, text=title, font=("Segoe UI", 16, "bold"),
            bg=BG, fg=NAVY
        ).pack(anchor="w")
        if subtitle:
            tk.Label(
                block, text=subtitle, font=("Segoe UI", 9),
                bg=BG, fg=MUTED
            ).pack(anchor="w", pady=(3, 0))

    def numeric_mean(column):
        if column not in df.columns:
            return "N/A"
        values = pd.to_numeric(df[column], errors="coerce")
        values = values[np.isfinite(values)]
        return f"{values.mean():,.2f}" if not values.empty else "N/A"

    def make_card(parent, title, value, accent, note=""):
        card = tk.Frame(
            parent, bg=WHITE, highlightbackground="#E2E8F0",
            highlightthickness=1, bd=0
        )
        tk.Frame(card, bg=accent, height=4).pack(fill="x")
        tk.Label(
            card, text=title, font=("Segoe UI", 9, "bold"),
            bg=WHITE, fg=MUTED
        ).pack(anchor="w", padx=15, pady=(12, 3))
        tk.Label(
            card, text=value, font=("Segoe UI", 19, "bold"),
            bg=WHITE, fg=accent
        ).pack(anchor="w", padx=15, pady=(0, 2))
        if note:
            tk.Label(
                card, text=note, font=("Segoe UI", 8),
                bg=WHITE, fg=MUTED
            ).pack(anchor="w", padx=15, pady=(0, 12))
        else:
            tk.Frame(card, bg=WHITE, height=12).pack()
        return card

    # ------------------------- KPI cards -------------------------
    section_title(
        body, "PROJECT OVERVIEW",
        "Key performance indicators calculated from the cleaned taxi dataset."
    )

    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    kpis = [
        ("TOTAL VALID TRIPS", f"{len(df):,}", BLUE, "Records after preprocessing"),
        ("DATASET FEATURES", f"{len(df.columns):,}", TEAL, "Available columns"),
        ("AVG. TRIP DISTANCE", f"{numeric_mean('trip_distance')} mi", ORANGE, "Miles per trip"),
        ("AVG. TRIP DURATION", f"{numeric_mean('trip_duration')} min", PURPLE, "Minutes per trip"),
        ("AVG. TRIP SPEED", f"{numeric_mean('average_speed')} km/h", "#0E7490", "Kilometres per hour"),
    ]

    kpi_row = tk.Frame(body, bg=BG)
    kpi_row.pack(fill="x", padx=22)
    for col in range(len(kpis)):
        kpi_row.grid_columnconfigure(col, weight=1, uniform="kpi")
    for col, item in enumerate(kpis):
        make_card(kpi_row, *item).grid(
            row=0, column=col, sticky="nsew", padx=6, pady=5
        )

    # ---------------------- Dataset quality ---------------------
    section_title(
        body, "DATASET QUALITY & SUMMARY",
        "A quick view of data completeness, size, and preprocessing results."
    )

    quality_box = tk.Frame(
        body, bg=WHITE, highlightbackground="#E2E8F0",
        highlightthickness=1
    )
    quality_box.pack(fill="x", padx=28, pady=(0, 8))

    quality_items = [
        ("Total records", f"{len(df):,}"),
        ("Total columns", f"{len(df.columns):,}"),
        ("Missing values", f"{missing_total:,}"),
        ("Duplicate records", f"{duplicate_total:,}"),
        ("Memory usage", f"{memory_mb:,.2f} MB"),
        ("Average speed", f"{numeric_mean('average_speed')} km/h"),
    ]

    for i, (label, value) in enumerate(quality_items):
        row, col = divmod(i, 3)
        cell = tk.Frame(quality_box, bg=WHITE)
        cell.grid(row=row, column=col, sticky="ew", padx=18, pady=12)
        quality_box.grid_columnconfigure(col, weight=1)
        tk.Label(
            cell, text=label.upper(), font=("Segoe UI", 8, "bold"),
            bg=WHITE, fg=MUTED
        ).pack(anchor="w")
        tk.Label(
            cell, text=value, font=("Segoe UI", 12, "bold"),
            bg=WHITE, fg=TEXT
        ).pack(anchor="w", pady=(3, 0))

    # --------------------- Visualization charts -----------------
    section_title(
        body, "ANALYTICAL VISUALIZATIONS",
        "All major analysis views in one place. Scroll down to explore the complete dashboard."
    )

    charts_container = tk.Frame(body, bg=BG)
    charts_container.pack(fill="both", expand=True, padx=22)

    fig = Figure(figsize=(15, 18), dpi=100, facecolor=BG)
    axes = fig.subplots(4, 2)
    fig.subplots_adjust(
        left=0.07, right=0.97, top=0.98, bottom=0.04,
        hspace=0.42, wspace=0.25
    )

    def style_axis(ax, title, xlabel=None, ylabel=None):
        ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY, pad=12)
        if xlabel:
            ax.set_xlabel(xlabel, color=TEXT)
        if ylabel:
            ax.set_ylabel(ylabel, color=TEXT)
        ax.set_facecolor(WHITE)
        ax.grid(axis="y", alpha=0.20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 1. Hourly demand
    if "pickup_hour" in df.columns:
        hourly = df.groupby("pickup_hour").size().reindex(range(24), fill_value=0)
        axes[0, 0].bar(hourly.index, hourly.values, color=BLUE, alpha=0.88)
        axes[0, 0].set_xticks(range(24))
        style_axis(axes[0, 0], "Hourly Taxi Demand", "Pickup hour", "Number of trips")
    else:
        axes[0, 0].set_visible(False)

    # 2. Trip duration distribution
    if "trip_duration" in df.columns:
        sns.histplot(
            pd.to_numeric(df["trip_duration"], errors="coerce").dropna(),
            bins=45, kde=True, color=PURPLE, ax=axes[0, 1]
        )
        style_axis(axes[0, 1], "Trip Duration Distribution", "Duration (minutes)", "Frequency")
    else:
        axes[0, 1].set_visible(False)

    # 3. Weekday demand
    if "weekday" in df.columns:
        weekday_names = ["Monday", "Tuesday", "Wednesday", "Thursday",
                         "Friday", "Saturday", "Sunday"]
        weekday_counts = df.groupby("weekday").size().reindex(range(7), fill_value=0)
        axes[1, 0].bar(weekday_names, weekday_counts.values, color=TEAL, alpha=0.9)
        axes[1, 0].tick_params(axis="x", rotation=18)
        style_axis(axes[1, 0], "Taxi Demand by Day of Week", "Day", "Number of trips")
    else:
        axes[1, 0].set_visible(False)

    # 4. Average speed distribution
    if "average_speed" in df.columns:
        sns.histplot(
            pd.to_numeric(df["average_speed"], errors="coerce").dropna(),
            bins=45, kde=True, color=ORANGE, ax=axes[1, 1]
        )
        style_axis(axes[1, 1], "Average Speed Distribution", "Speed (km/h)", "Frequency")
    else:
        axes[1, 1].set_visible(False)

    # 5. Rush-hour / traffic-period analysis
    if "traffic_period" in df.columns:
        period_order = ["Early Morning", "Morning Rush", "Afternoon",
                        "Evening Rush", "Night", "Unknown"]
        period_counts = df["traffic_period"].value_counts().reindex(
            [x for x in period_order if x in df["traffic_period"].unique()]
        )
        axes[2, 0].bar(
            period_counts.index, period_counts.values,
            color=["#64748B", BLUE, TEAL, ORANGE, PURPLE, "#94A3B8"][:len(period_counts)]
        )
        axes[2, 0].tick_params(axis="x", rotation=15)
        style_axis(axes[2, 0], "Taxi Demand by Traffic Period", "Traffic period", "Number of trips")
    else:
        axes[2, 0].set_visible(False)

    # 6. Distance versus duration (sampled for readability)
    if {"trip_distance", "trip_duration"}.issubset(df.columns):
        sample = df.sample(min(8000, len(df)), random_state=42)
        axes[2, 1].scatter(
            sample["trip_distance"], sample["trip_duration"],
            s=9, alpha=0.30, color=BLUE, edgecolors="none"
        )
        style_axis(axes[2, 1], "Trip Distance vs. Duration", "Distance (miles)", "Duration (minutes)")
    else:
        axes[2, 1].set_visible(False)

    # 7. Correlation heatmap
    corr_columns = [
        "trip_distance", "trip_duration", "average_speed",
        "pickup_hour", "weekday", "passenger_count"
    ]
    available = [c for c in corr_columns if c in df.columns]
    numeric = df[available].select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        sns.heatmap(
            numeric.corr(), annot=True, cmap="coolwarm", center=0,
            fmt=".2f", linewidths=0.5, ax=axes[3, 0],
            cbar_kws={"shrink": 0.8}
        )
        axes[3, 0].set_title(
            "Feature Correlation Heatmap",
            fontsize=12, fontweight="bold", color=NAVY, pad=12
        )
    else:
        axes[3, 0].set_visible(False)

    # 8. Weekday versus weekend
    if "is_weekend" in df.columns:
        weekend_counts = df["is_weekend"].value_counts().reindex([0, 1], fill_value=0)
        axes[3, 1].pie(
            weekend_counts.values,
            labels=["Weekday", "Weekend"],
            autopct="%1.1f%%",
            startangle=90,
            colors=[BLUE, TEAL],
            wedgeprops={"width": 0.42, "edgecolor": WHITE},
            textprops={"color": TEXT, "fontsize": 10}
        )
        axes[3, 1].set_title(
            "Weekday vs. Weekend Demand",
            fontsize=12, fontweight="bold", color=NAVY, pad=12
        )
    else:
        axes[3, 1].set_visible(False)

    chart_canvas = FigureCanvasTkAgg(fig, master=charts_container)
    chart_canvas.draw()
    chart_canvas.get_tk_widget().pack(fill="both", expand=True, pady=(0, 18))

    # --------------------- Report / file locations --------------
    section_title(body, "GENERATED PROJECT OUTPUTS", "Files created by the analysis pipeline.")

    outputs = [
        ("Processed dataset", PROCESSED_DATA_DIR / "clean_taxi_data.parquet"),
        ("Analysis summary", REPORT_DIR / "taxi_analysis_summary.csv"),
        ("Data quality report", REPORT_DIR / "data_quality_report.csv"),
        ("Graphs directory", GRAPH_DIR),
        ("Reports directory", REPORT_DIR),
    ]

    output_box = tk.Frame(body, bg=WHITE, highlightbackground="#E2E8F0", highlightthickness=1)
    output_box.pack(fill="x", padx=28, pady=(0, 20))
    for label, path in outputs:
        line = tk.Frame(output_box, bg=WHITE)
        line.pack(fill="x", padx=16, pady=7)
        tk.Label(
            line, text=label, width=22, anchor="w",
            font=("Segoe UI", 9, "bold"), bg=WHITE, fg=TEXT
        ).pack(side="left")
        tk.Label(
            line, text=str(path), anchor="w",
            font=("Segoe UI", 8), bg=WHITE, fg=MUTED,
            wraplength=1050, justify="left"
        ).pack(side="left", fill="x", expand=True)

    # --------------------------- Footer --------------------------
    footer = tk.Frame(body, bg=NAVY)
    footer.pack(fill="x", pady=(5, 0))
    tk.Label(
        footer,
        text="INTELLIGENT TAXI ROUTE OPTIMIZATION SYSTEM  |  ANALYSIS COMPLETED",
        font=("Segoe UI", 9, "bold"),
        bg=NAVY, fg=WHITE, pady=14
    ).pack()

    root.mainloop()


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        processed_df = main()

        # Launch the dashboard only after preprocessing,
        # reports, and all analytical visualizations are complete.
        display_final_dashboard(processed_df)

    except Exception as error:
        print_header("PROJECT EXECUTION FAILED")
        print(f"Error: {error}")
        raise
