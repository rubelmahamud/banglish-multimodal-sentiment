"""
Random 5k text+image subset of BanglishRev with ALL fields, CDN image URLs,
and automatic cleanup of the temporary image zips (disk stays small).

Install:  pip install -U huggingface_hub ijson
Run:      python build_banglishrev_random5k.py --target 5000 --zips 8

Output (in ./out):
  dataset.csv    flat table (lists stored as JSON strings)
  dataset.jsonl  one JSON per review, image fields as real lists
  images/        only the images of the sampled reviews

How it works:
  1. Randomly pick --zips image zips (seeded, reproducible).
  2. Stream the big JSON over HTTP (no full download) and keep reviews whose
     images live in those zips, until --pool candidates are collected.
  3. Randomly sample --target reviews from the pool.
  4. Download each chosen zip to a temp folder, extract only needed images,
     delete the zip immediately, then delete the temp folder.

Derived columns (NOT in the original data): weak_label (from rating), lang_group
(script/keyword heuristic). Buyer ID is replaced by a hash unless --keep-buyer-id.
"""
import argparse, csv, hashlib, json, os, random, re, shutil, zipfile
from collections import defaultdict, Counter

import ijson
from huggingface_hub import HfFileSystem, hf_hub_download, list_repo_files

REPO = "BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset"
BN = re.compile(r"[\u0980-\u09FF]")
LATIN = re.compile(r"[A-Za-z]")
BANGLISH = set("""valo bhalo kharap kharaf khub onek ta ti er ase ace nai nei dam dami
dilo diyeche pelam peyechi pailam hoyeche hoise kintu ar amar apnara shundor sundor
moto jinis jinish thik thikthak asol ashol dhonnobad dhonnyobad kinbo kinchi kine
ekdom bishshash bisshash taka sathe""".split())


def lang_group(text):
    has_bn, has_lat = bool(BN.search(text)), bool(LATIN.search(text))
    if has_bn and has_lat:
        return "code_mixed"
    if has_bn:
        return "bangla"
    words = re.findall(r"[a-z]+", text.lower())
    if words and sum(w in BANGLISH for w in words) / len(words) >= 0.15:
        return "banglish"
    return "english"


def weak_label(r):
    return "negative" if r <= 2 else "neutral" if r == 3 else "positive"


def zip_of(path):
    return path.split("/")[0] + ".zip"


def collect(fs, json_files, wanted_zips, min_chars, pool, drop_dupes):
    seen, recs = set(), []
    for jf in json_files:
        with fs.open(f"datasets/{REPO}/{jf}", "rb") as f:
            for prod in ijson.items(f, "item", use_float=True):
                meta = {k: prod.get(k) for k in (
                    "Product ID", "Category", "Parent Category", "Root Category",
                    "Number Of Reviews", "Average Rating", "Score Counts")}
                for rv in prod.get("Reviews", []):
                    text = (rv.get("Review Content") or "").strip()
                    imgs = [im for im in (rv.get("Images") or [])
                            if im.get("Resized Image Directory")
                            and zip_of(im["Resized Image Directory"]) in wanted_zips]
                    if len(text) < min_chars or not imgs:
                        continue
                    try:
                        rating = int(float(rv.get("Current Rating")))
                    except (TypeError, ValueError):
                        continue
                    if drop_dupes:
                        if text in seen:
                            continue
                        seen.add(text)
                    recs.append(dict(meta=meta, rv=rv, text=text,
                                     rating=rating, imgs=imgs))
                if len(recs) >= pool:
                    return recs
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--zips", type=int, default=8, help="how many random image zips to use")
    ap.add_argument("--pool", type=int, default=60000, help="stop streaming after N candidates")
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="out")
    ap.add_argument("--keep-buyer-id", action="store_true")
    ap.add_argument("--keep-dupes", action="store_true", help="keep exact-duplicate texts")
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    files = list_repo_files(REPO, repo_type="dataset")
    json_files = [f for f in files if f.lower().endswith(".json")]
    zip_map = {os.path.basename(f): f for f in files if f.lower().endswith(".zip")}
    print("JSON files:", json_files, "| image zips:", len(zip_map))

    wanted = set(rnd.sample(sorted(zip_map), min(a.zips, len(zip_map))))
    print("Random zips:", sorted(wanted))

    fs = HfFileSystem()
    recs = collect(fs, json_files, wanted, a.min_chars, a.pool, not a.keep_dupes)
    print("Candidate reviews:", len(recs))
    if len(recs) < a.target:
        print(f"WARNING: only {len(recs)} candidates < target. Raise --zips / --pool.")
    sample = rnd.sample(recs, min(a.target, len(recs)))

    # ---- extract only needed images, deleting each zip right after use
    img_dir = os.path.join(a.out, "images")
    tmp_dir = os.path.join(a.out, "_tmp_zips")
    os.makedirs(img_dir, exist_ok=True)
    need = defaultdict(list)  # zip -> [(basename, sample_idx)]
    for i, r in enumerate(sample):
        for im in r["imgs"]:
            p = im["Resized Image Directory"]
            need[zip_of(p)].append((os.path.basename(p), i))
    got = defaultdict(list)  # sample_idx -> [local image paths]
    for zname, items in need.items():
        zpath = hf_hub_download(REPO, zip_map[zname], repo_type="dataset", local_dir=tmp_dir)
        with zipfile.ZipFile(zpath) as zf:
            members = {os.path.basename(n): n for n in zf.namelist() if not n.endswith("/")}
            for base, i in items:
                if base in members:
                    with zf.open(members[base]) as src, open(os.path.join(img_dir, base), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    got[i].append(os.path.join("images", base))
        os.remove(zpath)  # free disk immediately
        print("done + deleted", zname)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # ---- write outputs
    cols = ["product_id", "category", "parent_category", "root_category",
            "product_num_reviews", "product_avg_rating", "product_score_counts",
            "buyer", "rating", "weak_label", "lang_group", "review_text",
            "review_date", "date_bought", "likes", "dislikes", "seller_reply",
            "num_images", "image_urls", "image_files"]
    rows = []
    for i, r in enumerate(sample):
        if not got.get(i):
            continue  # image missing in zip -> skip
        rv, m = r["rv"], r["meta"]
        buyer = rv.get("Buyer ID")
        if not a.keep_buyer_id:
            buyer = hashlib.sha1(str(buyer).encode()).hexdigest()[:10]
        rows.append(dict(
            product_id=m["Product ID"], category=m["Category"],
            parent_category=m["Parent Category"], root_category=m["Root Category"],
            product_num_reviews=m["Number Of Reviews"], product_avg_rating=m["Average Rating"],
            product_score_counts=m["Score Counts"], buyer=buyer,
            rating=r["rating"], weak_label=weak_label(r["rating"]),
            lang_group=lang_group(r["text"]), review_text=r["text"],
            review_date=rv.get("Review Date"), date_bought=rv.get("Date Bought"),
            likes=rv.get("Likes"), dislikes=rv.get("Dislikes"),
            seller_reply=rv.get("Reply"), num_images=len(got[i]),
            image_urls=[im.get("Image URL") for im in r["imgs"]],
            image_files=got[i]))

    with open(os.path.join(a.out, "dataset.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "dataset.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k in ("product_score_counts", "image_urls", "image_files"):
                r[k] = json.dumps(r[k], ensure_ascii=False)
            w.writerow(r)

    print(f"Done: {len(rows)} rows -> {a.out}/dataset.csv, dataset.jsonl")
    print("Label dist:", Counter(r["weak_label"] for r in rows))
    print("Lang dist:", Counter(r["lang_group"] for r in rows))
    print("Root categories:", Counter(r["root_category"] for r in rows).most_common(5))


if __name__ == "__main__":
    main()
