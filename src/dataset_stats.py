"""
First look at our subsets (EDA): summary tables and simple charts.

  --subset random5k  (default) the random 5,000-review subset
                     reads data/dataset.jsonl, or data/dataset.csv if the JSONL file is not there
                     writes results/summary.md (Tables 1.2 to 1.5 in Chapter 1) and results/figures/
  --subset balanced  the balanced 12,000-review subset (build_banglishrev_balanced.py)
                     reads data/dataset_balanced.jsonl, or data/dataset_balanced.csv
                     writes results/balanced/summary.md (Table 1.6) and results/balanced/figures/

The JSONL files are not pushed to GitHub, so after cloning the repo the CSV files are used.

Run:  python src/dataset_stats.py
      python src/dataset_stats.py --subset balanced
"""
import argparse
import json
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SUBSETS = {
    # name: (JSONL file, CSV file, output folder, title)
    "random5k": ("data/dataset.jsonl", "data/dataset.csv", "results", "Random 5,000-review subset"),
    "balanced": ("data/dataset_balanced.jsonl", "data/dataset_balanced.csv", "results/balanced",
                 "Balanced 12,000-review subset"),
}
JSON_COLS = ["product_score_counts", "image_urls", "image_files"]  # stored as JSON text in the CSV
DATA_JSONL, DATA_CSV, OUT, TITLE = SUBSETS["random5k"]
FIG = os.path.join(OUT, "figures")

BLUE = "#257de0"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


def bar_chart(counts, title, xlabel, fname, horizontal=False):
    total = sum(counts.values)
    fig, ax = plt.subplots(figsize=(7, 4) if not horizontal else (7, 5))
    if horizontal:
        bars = ax.barh(counts.index, counts.values, color=BLUE, height=0.6)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Number of reviews")
        for b, v in zip(bars, counts.values):
            ax.text(b.get_width() + total * 0.005, b.get_y() + b.get_height() / 2,
                    f"{v:,} ({v / total:.1%})", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, counts.max() * 1.25)
    else:
        bars = ax.bar(counts.index, counts.values, color=BLUE, width=0.6)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of reviews")
        for b, v in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + total * 0.008,
                    f"{v:,}\n({v / total:.1%})", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title(title)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def load_data():
    """Read the JSONL file if we have it, otherwise the CSV from GitHub."""
    if os.path.exists(DATA_JSONL):
        return pd.read_json(DATA_JSONL, lines=True), DATA_JSONL
    if not os.path.exists(DATA_CSV):
        raise SystemExit(f"No data found. Put {DATA_JSONL} or {DATA_CSV} in place first.")
    # keep_default_na=False keeps texts like "NA" or empty replies as normal strings
    df = pd.read_csv(DATA_CSV, encoding="utf-8-sig", keep_default_na=False,
                     dtype={"buyer": str})
    for col in JSON_COLS:
        if col in df:          # the balanced subset has no image_files column
            df[col] = df[col].apply(json.loads)
    return df, DATA_CSV


def main():
    global DATA_JSONL, DATA_CSV, OUT, TITLE, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=sorted(SUBSETS), default="random5k")
    DATA_JSONL, DATA_CSV, OUT, TITLE = SUBSETS[ap.parse_args().subset]
    FIG = os.path.join(OUT, "figures")
    os.makedirs(FIG, exist_ok=True)
    setup_style()

    df, source = load_data()
    print("Reading", source)
    df["words"] = df["review_text"].str.split().str.len()
    n = len(df)

    # ---- charts
    labels = df["weak_label"].value_counts().reindex(["positive", "neutral", "negative"])
    labels.index = ["Positive (4-5 stars)", "Neutral (3 stars)", "Negative (1-2 stars)"]
    bar_chart(labels, "Weak sentiment labels", "Label", "label_distribution.png")

    stars = df["rating"].value_counts().sort_index()
    stars.index = [f"{i} star" for i in stars.index]
    bar_chart(stars, "Star ratings", "Rating", "rating_distribution.png")

    lang = df["lang_group"].value_counts()
    lang.index = [s.replace("_", "-").capitalize() for s in lang.index]
    bar_chart(lang, "Language groups (rule-based)", "Language group", "language_groups.png")

    cats = df["root_category"].value_counts()
    bar_chart(cats, "Main product categories", "", "categories.png", horizontal=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["words"].clip(upper=60), bins=range(0, 62, 2), color=BLUE,
            edgecolor="white", linewidth=1.5)
    ax.axvline(df["words"].median(), color=INK, linewidth=1.5, linestyle="--")
    ax.text(df["words"].median() + 1, ax.get_ylim()[1] * 0.9,
            f"median = {df['words'].median():.0f} words", color=INK, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Words per review (60+ shown as 60)")
    ax.set_ylabel("Number of reviews")
    ax.set_title("Review length")
    fig.savefig(os.path.join(FIG, "review_length.png"))
    plt.close(fig)

    # ---- numbers for the report
    def pct(x):
        return f"{x:,} ({x / n:.1%})"

    dates = pd.to_datetime(df["review_date"], errors="coerce")
    has_reply = df["seller_reply"].fillna("").astype(str).str.strip().ne("").sum()
    summary = [
        ("Total reviews", f"{n:,}"),
        ("Unique products", f"{df['product_id'].nunique():,}"),
        ("Product categories", f"{df['category'].nunique()} sub-categories under "
                               f"{df['root_category'].nunique()} main categories"),
        ("Total images", f"{df['num_images'].sum():,} ({df['num_images'].min()} to "
                         f"{df['num_images'].max()} per review)"),
        ("Reviews with more than one image", pct((df["num_images"] > 1).sum())),
        ("Review dates", f"{dates.min():%B %Y} to {dates.max():%B %Y}"),
        ("Average review length", f"{df['words'].mean():.1f} words "
                                  f"(median {df['words'].median():.0f})"),
        ("Very short reviews (5 words or fewer)", pct((df["words"] <= 5).sum())),
        ("Reviews with emojis", pct(df["review_text"].str.contains(EMOJI).sum())),
        ("Reviews with a seller reply", pct(has_reply)),
        ("Duplicate review texts", f"{df['review_text'].duplicated().sum()}"),
    ]

    lines = ["# Subset summary" if OUT == "results" else f"# {TITLE}: summary", "",
             f"Made by `src/dataset_stats.py` from `{source}`.", "",
             "## Overview", "", "| Item | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary]

    lines += ["", "## Weak labels", "",
              "| Label | Reviews | Percentage | Median length (words) |", "|---|---|---|---|"]
    for lab in ["positive", "neutral", "negative"]:
        part = df[df["weak_label"] == lab]
        lines.append(f"| {lab} | {len(part):,} | {len(part) / n:.1%} | "
                     f"{part['words'].median():.0f} |")

    lines += ["", "## Language groups", "", "| Group | Reviews | Percentage |", "|---|---|---|"]
    for g, c in df["lang_group"].value_counts().items():
        lines.append(f"| {g} | {c:,} | {c / n:.1%} |")

    lines += ["", "## Main categories", "", "| Category | Reviews | Percentage |", "|---|---|---|"]
    for g, c in df["root_category"].value_counts().items():
        lines.append(f"| {g} | {c:,} | {c / n:.1%} |")

    lines += ["", "## Language group by label (%)", "",
              df.pipe(lambda d: pd.crosstab(d["lang_group"], d["weak_label"], normalize="index")
                      .mul(100).round(1)).to_markdown(), ""]

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"{n} reviews | labels: {dict(Counter(df['weak_label']))}")
    print(f"wrote {OUT}/summary.md and {len(os.listdir(FIG))} figures")


if __name__ == "__main__":
    main()
