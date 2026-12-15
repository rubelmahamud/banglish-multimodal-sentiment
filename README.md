# Explainable Multimodal Sentiment Analysis of Code-Mixed Bangladeshi Product Reviews

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rubelmahamud/banglish-multimodal-sentiment/blob/main/notebooks/banglishrev_5k_pipeline.ipynb)

BSc thesis project, Department of Computer Science and Engineering, World University of Bangladesh.

**Team (Batch 66/B):** Rubel Mahamud (4055), Mahfujul Islam Ahad (4053), Md. Mezbaul Hasan (4052)
**Supervisor:** Zannatul Fardaush Tripty, Lecturer, Department of CSE

## About

We want to classify Bangladeshi e-commerce reviews as positive, neutral or negative using both the
review text and the photo uploaded by the customer. Reviews are written in Bangla, English, Banglish
(Bangla in English letters) or a mix of them. We also want the model to show why it made a decision,
for example which words and which part of the image were important.

## Dataset

We use [BanglishRev](https://huggingface.co/datasets/BanglishRev/bangla-english-and-code-mixed-ecommerce-review-dataset)
(1.74 million reviews, about 54 GB with images). It is too big for us to use fully, so we built a
random subset of **5,000 reviews with images** using `src/build_banglishrev_random5k.py`.

- Random seed 42, so the same subset can be built again.
- Only reviews with at least 3 characters and at least one image are kept. Exact duplicate texts are removed.
- Buyer IDs are replaced with a short hash.
- Two new columns are added:
  - `weak_label`: from star rating (1-2 negative, 3 neutral, 4-5 positive)
  - `lang_group`: bangla / english / banglish / code_mixed, from a simple letter and word rule

The full 5,000-review subset is in `data/dataset.csv` (one row per review; the list columns
`product_score_counts`, `image_urls` and `image_files` are stored as JSON text). The images and
`data/dataset.jsonl` are not pushed because of their size. The images can be opened from the links in
`image_urls`, or rebuilt with the notebook. `data/sample_100.csv` has 100 random rows for a quick look.

## Repository structure

```
notebooks/
  banglishrev_5k_pipeline.ipynb   runs everything below in Colab, step by step
src/
  build_banglishrev_random5k.py   builds the 5,000-review subset from Hugging Face
  dataset_stats.py                first analysis of the subset, makes the tables and charts
data/
  dataset.csv                     the full 5,000-review subset
  sample_100.csv                  100 example rows
results/
  summary.md                      numbers used in Chapter 1
  figures/                        charts
docs/
  Thesis_Proposal_...pdf          our approved proposal
```

## How to run

### Option 1: Google Colab (easiest)

Open `notebooks/banglishrev_5k_pipeline.ipynb` with the "Open In Colab" button above and run all cells
(Runtime -> Run all). It gets the code, builds the 5,000-review subset, checks that it matches ours
(4,237 positive, 218 neutral, 545 negative), and makes all the tables and charts. No GPU is needed,
and no login or token is needed to get the code.

### Option 2: On your own computer

If you only want the analysis, you do not need to build anything. `data/dataset.csv` is already in
the repo, and the script reads it when `data/dataset.jsonl` is not there:

```bash
pip install -r requirements.txt
python src/dataset_stats.py
```

To build the subset again from BanglishRev (this also downloads the images):

```bash
# 1. build the subset (downloads only what is needed, writes to ./out)
python src/build_banglishrev_random5k.py --target 5000 --zips 8

# 2. move out/dataset.jsonl to data/, then make the summary and charts
python src/dataset_stats.py
```

## Progress

- [x] Thesis proposal
- [x] Built the random 5,000-review subset
- [x] First analysis of the subset ([results/summary.md](results/summary.md))
- [ ] Exploratory data analysis (more charts, image quality)
- [ ] Manual labelling of about 500 reviews to check the weak labels
- [ ] Text cleaning and image preprocessing, train/validation/test split (70/15/15)
- [ ] Baseline: TF-IDF + Logistic Regression
- [ ] Text models (BanglishBERT, XLM-R), image model (EfficientNet-B0)
- [ ] Multimodal fusion (early and late)
- [ ] Explanations with SHAP and Grad-CAM

## First results on the subset

| Weak label | Reviews | Percentage |
|---|---|---|
| Positive | 4,237 | 84.7% |
| Neutral | 218 | 4.4% |
| Negative | 545 | 10.9% |

![Weak labels](results/figures/label_distribution.png)
![Language groups](results/figures/language_groups.png)
![Review length](results/figures/review_length.png)
![Main categories](results/figures/categories.png)

Main points so far:
- The data is very imbalanced. Most reviews are positive and neutral reviews are rare.
- About one in five reviews has 5 words or fewer, so the image can help.
- Negative reviews are longer (median 17 words) than positive ones (median 10 words).
- Our language rule misses some Banglish reviews, so the real share of Banglish is likely higher than 10.1%.

## Reference

M. N. Shamael, S. Nawshin, S. Shatabda, and S. Islam, "BanglishRev: A large-scale Bangla-English and
code-mixed dataset of product reviews in e-commerce," arXiv:2412.13161, 2024.
The dataset is shared under CC BY-NC-SA 4.0. We use it only for academic research.
