# Manual annotation (500 reviews)

These 500 reviews are taken out of the balanced subset by the notebook (Section 2a, seed 42) and are
never used for training. Two of us label them by hand, so that we can measure how much we agree
(Cohen's kappa) and test the models on labels that are more reliable than the star ratings.

| File | Who fills it |
|---|---|
| `annotation_A.csv` | Annotator A |
| `annotation_B.csv` | Annotator B |

Both files have the same 500 reviews and four columns: `id`, `text`, `image_url` and `label`.
The star rating is hidden on purpose.

## How to label

1. Open your own file in Google Sheets (File > Import > Upload). Excel may break the Bangla text.
2. Read the review. If the text is not clear, open the image link.
3. Write one word in the `label` column:
   - `positive`: the customer is happy with the product or the service.
   - `negative`: the customer is unhappy (broken, fake, wrong item, bad quality, late delivery and so on).
   - `neutral`: no clear feeling, or good and bad points are mixed in a balanced way, or only a
     question or a fact.
4. Do not change the `id`, `text` or `image_url` columns, and do not sort or delete rows.
5. Do not discuss the labels with the other annotator until both files are finished.
6. Download the sheet as CSV (File > Download > Comma-separated values) and save it with the same file
   name in this folder. Then push it to GitHub.

## After both files are done

Run `notebooks/full_research_pipeline.ipynb` again on a T4 GPU. Section 2a reads the labels from this
folder, and Section 18 gives the agreement (kappa) and the results of all models on the reviews where
both annotators agree. If a third person settles a disagreement, put that label in both files.
