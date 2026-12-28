# First full run of the research notebook

Results of `notebooks/full_research_pipeline.ipynb` on the balanced 12,000-review subset.
The notebook with all its outputs is saved here as `full_research_pipeline_run.ipynb`.

## Run settings

| Item | Value |
|---|---|
| Date | 28 December 2026 |
| Hardware | Google Colab, T4 GPU |
| Settings | `QUICK_TEST = False` (full data), seed 42 |
| Labels used | Weak labels from the star rating (1-2 negative, 3 neutral, 4-5 positive) |

All numbers below are measured against these weak labels. The manual (gold) labels are not
ready yet, so the agreement (Cohen's kappa) and the results on the gold set are still missing.

## Data used

| Step | Reviews |
|---|---|
| Balanced subset | 12,000 |
| After cleaning (empty text and AliExpress images removed) | 11,956 |
| Kept aside for manual labelling | 500 |
| Removed because they share a product with the annotation set | 886 |
| Left for train, validation and test | 10,570 |
| Images downloaded / failed | 11,007 / 63 |
| Train / validation / test (only reviews with an image) | 7,359 / 1,577 / 1,576 |

The split is by product, so all reviews of one product are in the same part.

## Model results on the test set (1,576 reviews)

| Model | Input | Accuracy | Macro F1 | F1 negative | F1 neutral | F1 positive |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | text | 0.703 | 0.704 | 0.751 | 0.616 | 0.745 |
| BanglishBERT | text | 0.735 | 0.737 | 0.757 | 0.655 | 0.797 |
| XLM-RoBERTa | text | 0.737 | 0.737 | 0.771 | 0.642 | 0.797 |
| EfficientNet-B0 | image | 0.373 | 0.367 | 0.441 | 0.281 | 0.379 |
| Early fusion | text + image | 0.728 | 0.729 | 0.764 | 0.640 | 0.783 |
| Late fusion | text + image | 0.734 | 0.733 | 0.773 | 0.636 | 0.790 |

Full table: `results.csv`. Confusion matrices: `figures/cm_*.png`.

- The two transformer models are best (macro F1 0.737). XLM-RoBERTa was chosen for fusion
  because it had the higher validation score (0.717 against 0.707).
- The image-only model is only a little better than chance (0.33 for three classes). Its
  validation score was highest after epoch 2 and then went down, so it overfits.
- Adding the image did not improve the text model: the best fusion model is 0.004 macro F1
  below XLM-RoBERTa.
- Neutral is the hardest class for every model. XLM-RoBERTa mixes it up with both negative
  (118 neutral reviews predicted negative) and positive (75), while negative and positive are
  rarely confused with each other (19 and 22).

## Results by review length and script (macro F1)

| Model | Long (>5 words) | Short (≤5 words) | Bangla script | Latin script | Mixed script |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.706 | 0.678 | 0.694 | 0.709 | 0.682 |
| BanglishBERT | 0.744 | 0.668 | 0.715 | 0.743 | 0.770 |
| XLM-RoBERTa | 0.747 | 0.653 | 0.736 | 0.738 | 0.712 |
| EfficientNet-B0 | 0.361 | 0.393 | 0.369 | 0.366 | 0.328 |
| Early fusion | 0.741 | 0.635 | 0.723 | 0.730 | 0.710 |
| Late fusion | 0.743 | 0.652 | 0.737 | 0.731 | 0.700 |

Test reviews in each group: long 1,339, short 237, Bangla 586, Latin 885, mixed 103.
Short reviews are harder for all text models, and the image did not help them either.

## How much each input is used (modality masking, early fusion model)

The text or the image is replaced by an empty input, and we measure how much the probability
of the predicted class goes down. `image_share` = image drop / (text drop + image drop).

| Group | Text drop | Image drop | Image share |
|---|---|---|---|
| Negative | 0.553 | 0.044 | 0.127 |
| Neutral | 0.375 | 0.023 | 0.159 |
| Positive | 0.461 | 0.030 | 0.130 |
| Long reviews | 0.471 | 0.030 | 0.133 |
| Short reviews | 0.419 | 0.043 | 0.166 |
| Emoji / other script | 0.206 | 0.102 | 0.471 |

The model depends mostly on the text. The image is used a little more for short reviews and
for reviews that are mostly emojis. Results by main category are in the notebook (image share
from 0.105 to 0.176).

## Faithfulness of the explanations (deletion test)

We remove the most important 20% of words (SHAP) or image regions (Grad-CAM) and compare
with removing a random 20%.

| Explanation | Cases | Drop (important parts removed) | Drop (random parts removed) |
|---|---|---|---|
| Text (SHAP) | 50 | 0.272 | 0.055 |
| Image (Grad-CAM) | 50 | 0.055 | 0.004 |

Both explanations point to parts that matter more than random parts. The effect is much
larger for text, which matches the masking result above. In several Grad-CAM examples
(`figures/gradcam.png`) the heat is on the background rather than on the product.

## Stars and text that disagree

In 184 of the 1,576 test reviews (11.7%) the best model says something different from the
stars with a confidence of 0.8 or more.

| Stars say \ model says | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | - | 24 | 12 |
| Neutral | 61 | - | 38 |
| Positive | 14 | 35 | - |

The largest group is 3-star reviews that the model calls negative (61). The cases with the
highest confidence are 3-star or 5-star reviews whose text is clearly negative, for example
about a wrong or broken product. This shows that the weak labels contain noise, which is why
we also need the manual labels.

## Still to do

- Manual labelling of the 500 kept-aside reviews by two annotators, then Cohen's kappa and
  the results on the gold set.
- Checking about 50 text and image explanations by hand (`check_*_explanations.csv`).
