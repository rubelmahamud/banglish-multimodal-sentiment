"""
Class-balanced text+image subset of BanglishRev (main data for the experiments).

The random 5k subset (build_banglishrev_random5k.py) has only 218 neutral reviews,
so models cannot learn the neutral class from it. The proposal (Section 7.1) asks
for a class-balanced subset of about 10,000-20,000 reviews. This script makes one.

Install:  pip install -U huggingface_hub ijson
Run:      python src/build_banglishrev_balanced.py --per-class 4000

Output (in ./out_balanced):
  dataset_balanced.csv    flat table (lists stored as JSON strings)
  dataset_balanced.jsonl  one JSON per review, lists as real lists

How it works:
  1. Stream the big review JSON over HTTP (no full download).
  2. Keep reviews that have text, a valid star rating and at least one image URL.
     Exact duplicate texts are dropped (the first one is kept), like the 5k script.
  3. Keep a random sample of --pool reviews for each label while streaming
     (reservoir sampling, seeded, so the result is the same every time).
  4. Keep at most --max-per-product reviews from one product, so a few
     popular products do not fill the data.
  5. Take --per-class reviews from each label and shuffle.

Images are not downloaded here. The notebook downloads the first image of each
review from its URL. That is much smaller than the 52 GB of image zips.
Labels and lang_group are made the same way as in the 5k script.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

import ijson
from huggingface_hub import HfFileSystem, list_repo_files

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_banglishrev_random5k import REPO, lang_group, weak_label  # same rules as the 5k subset

LABELS = ["negative", "neutral", "positive"]
COLS = ["product_id", "category", "parent_category", "root_category",
        "product_num_reviews", "product_avg_rating", "product_score_counts",
        "buyer", "rating", "weak_label", "lang_group", "review_text",
        "review_date", "date_bought", "likes", "dislikes", "seller_reply",
        "num_images", "image_urls"]


def make_row(meta, rv, text, rating, urls, keep_buyer_id):
    buyer = rv.get("Buyer ID")
    if not keep_buyer_id:
        buyer = hashlib.sha1(str(buyer).encode()).hexdigest()[:10]
    return dict(
        product_id=meta["Product ID"], category=meta["Category"],
        parent_category=meta["Parent Category"], root_category=meta["Root Category"],
        product_num_reviews=meta["Number Of Reviews"], product_avg_rating=meta["Average Rating"],
        product_score_counts=meta["Score Counts"], buyer=buyer,
        rating=rating, weak_label=weak_label(rating), lang_group=lang_group(text),
        review_text=text, review_date=rv.get("Review Date"), date_bought=rv.get("Date Bought"),
        likes=rv.get("Likes"), dislikes=rv.get("Dislikes"), seller_reply=rv.get("Reply"),
        num_images=len(urls), image_urls=urls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=4000)
    ap.add_argument("--pool", type=int, default=8000, help="random reviews kept per label while streaming")
    ap.add_argument("--max-per-product", type=int, default=20)
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="out_balanced")
    ap.add_argument("--keep-buyer-id", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    json_files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.lower().endswith(".json")]
    print("JSON files:", json_files)

    fs = HfFileSystem()
    seen = set()                       # texts we already took (to drop exact duplicates)
    pool = {lab: [] for lab in LABELS}  # random sample per label
    found = Counter()                   # how many valid reviews of each label we saw
    for jf in json_files:
        with fs.open(f"datasets/{REPO}/{jf}", "rb") as f:
            for n_prod, prod in enumerate(ijson.items(f, "item", use_float=True), 1):
                meta = {k: prod.get(k) for k in (
                    "Product ID", "Category", "Parent Category", "Root Category",
                    "Number Of Reviews", "Average Rating", "Score Counts")}
                for rv in prod.get("Reviews", []):
                    text = (rv.get("Review Content") or "").strip()
                    urls = [im.get("Image URL") for im in (rv.get("Images") or []) if im.get("Image URL")]
                    if len(text) < a.min_chars or not urls or text in seen:
                        continue
                    try:
                        rating = int(float(rv.get("Current Rating")))
                    except (TypeError, ValueError):
                        continue
                    if not 1 <= rating <= 5:
                        continue
                    seen.add(text)
                    lab = weak_label(rating)
                    found[lab] += 1
                    row = make_row(meta, rv, text, rating, urls, a.keep_buyer_id)
                    # reservoir sampling: every review of this label has the same chance to stay
                    if len(pool[lab]) < a.pool:
                        pool[lab].append(row)
                    else:
                        j = rnd.randrange(found[lab])
                        if j < a.pool:
                            pool[lab][j] = row
                if n_prod % 20000 == 0:
                    print(f"  {n_prod:,} products read | reviews with text+image: {dict(found)}", flush=True)

    print("All usable reviews (text + image, no duplicates):", dict(found))

    # limit reviews per product, then take the same number from each label
    rows = [r for lab in LABELS for r in pool[lab]]
    rnd.shuffle(rows)
    per_product = Counter()
    by_label = defaultdict(list)
    for r in rows:
        if per_product[r["product_id"]] < a.max_per_product:
            per_product[r["product_id"]] += 1
            by_label[r["weak_label"]].append(r)
    final = []
    for lab in LABELS:
        if len(by_label[lab]) < a.per_class:
            print(f"WARNING: only {len(by_label[lab])} {lab} reviews, raise --pool")
        final += by_label[lab][:a.per_class]
    rnd.shuffle(final)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "dataset_balanced.jsonl"), "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "dataset_balanced.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in final:
            r = dict(r)
            for k in ("product_score_counts", "image_urls"):
                r[k] = json.dumps(r[k], ensure_ascii=False)
            w.writerow(r)

    print(f"Done: {len(final)} rows -> {a.out}/dataset_balanced.csv, dataset_balanced.jsonl")
    print("Label dist:", Counter(r["weak_label"] for r in final))
    print("Products:", len({r['product_id'] for r in final}))


if __name__ == "__main__":
    main()
