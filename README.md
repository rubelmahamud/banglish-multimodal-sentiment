# Explainable Multimodal Sentiment Analysis of Code-Mixed Bangladeshi Product Reviews

**Full research notebook (models + explanations, needs a T4 GPU):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rubelmahamud/banglish-multimodal-sentiment/blob/main/notebooks/full_research_pipeline.ipynb)

**First data analysis of the random 5k subset (no GPU needed):**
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
(1.74 million reviews, about 54 GB with images). It is too big for us to use fully, so we use two
subsets.

### 1. Random 5k subset (first analysis, Chapter 1)

A random subset of **5,000 reviews with images**, built with `src/build_banglishrev_random5k.py`.

- Random seed 42, so the same subset can be built again.
- Only reviews with at least 3 characters and at least one image are kept. Exact duplicate texts are removed.
- Buyer IDs are replaced with a short hash.
- Two new columns are added:
  - `weak_label`: from star rating (1-2 negative, 3 neutral, 4-5 positive)
  - `lang_group`: bangla / english / banglish / code_mixed, from a simple letter and word rule

The full 5,000-review subset is in `data/dataset.csv` (one row per review; the list columns
`product_score_counts`, `image_urls` and `image_files` are stored as JSON text). The images and
`data/dataset.jsonl` are not pushed because of their size. The images can be opened from the links in
`image_urls`, or rebuilt with the notebook. `data/sample_100_dataset.csv` has 100 random rows of this
subset with all columns, for a quick look.

This subset showed that only 4.4% of the reviews are neutral (218 reviews). That is too few for a model
to learn the neutral class, so we made a second, class-balanced subset for the experiments.

### 2. Balanced 12k subset (main data for the experiments)

`data/dataset_balanced.csv` has **12,000 reviews: 4,000 negative, 4,000 neutral and 4,000 positive**,
as planned in our proposal (Section 7.1, a class-balanced subset of about 10,000 to 20,000 reviews).
It is built with `src/build_banglishrev_balanced.py`:

- The script reads the whole review file once. It keeps reviews with text (at least 3 characters), a star
  rating and at least one image. Exact duplicate texts are removed. This left 379,959 positive, 50,887
  negative and 19,229 neutral reviews.
- From these it takes a random sample for each label (seed 42), with at most 20 reviews from one product.
  The 12,000 reviews come from 7,571 products.
- Labels, `lang_group` and the buyer ID hash are made the same way as in the 5k subset.
- Images are not stored. The notebook downloads the first image of each review from its URL.

The summary of this subset is in [results/balanced/summary.md](results/balanced/summary.md)
(made with `python src/dataset_stats.py --subset balanced`).

## Repository structure

```
notebooks/
  full_research_pipeline.ipynb    full research: data, EDA, models, fusion, SHAP, Grad-CAM, evaluation
  banglishrev_5k_pipeline.ipynb   rebuilds the 5k subset and runs the first analysis
src/
  build_banglishrev_random5k.py   builds the random 5,000-review subset from Hugging Face
  build_banglishrev_balanced.py   builds the balanced 12,000-review subset from Hugging Face
  dataset_stats.py                first analysis of the 5k subset, makes the tables and charts
data/
  dataset.csv                     the random 5,000-review subset
  dataset_balanced.csv            the balanced 12,000-review subset (used for the models)
  sample_100_dataset.csv          100 example rows of the 5k subset
annotation/
  annotation_A.csv, annotation_B.csv   the 500 reviews for manual labelling (guide in annotation/README.md)
results/
  summary.md, figures/            numbers and charts of the 5k subset (Chapter 1, Tables 1.2 to 1.5)
  balanced/                       numbers and charts of the balanced 12k subset (Table 1.6)
  full_run/                       results of the first full notebook run (model scores, figures,
                                  and the notebook with all outputs)
docs/
  Thesis_Proposal_...pdf          our approved proposal
```

## How to run

### Full research notebook

Open `notebooks/full_research_pipeline.ipynb` with the first "Open In Colab" button above, choose
`Runtime -> Change runtime type -> T4 GPU`, and run all cells. It follows the methodology of our
proposal (Section 7):

1. Load and clean the balanced 12k subset, download the images
2. Take out 500 reviews for manual labelling by two annotators (never used for training)
3. EDA, including image size, brightness and sharpness
4. Train / validation / test split (70/15/15), stratified by label, with each product in only one part
5. Text models: TF-IDF + Logistic Regression, BanglishBERT, XLM-RoBERTa
6. Image model: EfficientNet-B0
7. Early fusion and late fusion, and a comparison of all models (RQ1, RQ2, H1)
8. Explanations: SHAP for the text, Grad-CAM for the image, and text/image masking for the
   contribution of each modality (RQ3, H2)
9. Deletion test for the faithfulness of the explanations, and reviews where the stars and the model disagree (RQ4)
10. Cohen's kappa and the final results on the manual labels

A full run takes about 45 to 60 minutes. Set `QUICK_TEST = True` in the settings cell to check the code
on a few hundred reviews first. All results are saved in `work/outputs` (or in Google Drive with
`USE_DRIVE = True`) and zipped at the end.

### Option 1: First analysis in Google Colab

Open `notebooks/banglishrev_5k_pipeline.ipynb` with the second "Open In Colab" button above and run all cells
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

To build the 5k subset again from BanglishRev (this also downloads the images):

```bash
# 1. build the subset (downloads only what is needed, writes to ./out)
python src/build_banglishrev_random5k.py --target 5000 --zips 8

# 2. move out/dataset.jsonl to data/, then make the summary and charts
python src/dataset_stats.py
```

To build the balanced 12k subset again (reads about 2 GB over the internet, takes about 15 minutes):

```bash
python src/build_banglishrev_balanced.py --per-class 4000
# the result is in out_balanced/dataset_balanced.csv
```

## Progress

- [x] Thesis proposal
- [x] Built the random 5,000-review subset
- [x] First analysis of the subset ([results/summary.md](results/summary.md))
- [x] Built the balanced 12,000-review subset for the experiments
- [x] Full research notebook: EDA with image quality, cleaning, split, all models, fusion, SHAP,
      Grad-CAM, modality masking, deletion test and kappa
- [x] First full run on a Colab T4 GPU ([results/full_run/summary.md](results/full_run/summary.md))
- [ ] Manual labelling of the 500 annotation reviews (two annotators, [annotation/](annotation/README.md))
- [ ] Checking about 50 explanations by hand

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
