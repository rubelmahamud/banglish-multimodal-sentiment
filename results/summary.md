# Subset summary

Made by `src/dataset_stats.py` from `data/dataset.jsonl`.

## Overview

| Item | Value |
|---|---|
| Total reviews | 5,000 |
| Unique products | 1,503 |
| Product categories | 348 sub-categories under 12 main categories |
| Total images | 9,708 (1 to 6 per review) |
| Reviews with more than one image | 2,524 (50.5%) |
| Review dates | September 2019 to April 2024 |
| Average review length | 15.6 words (median 11) |
| Very short reviews (5 words or fewer) | 1,130 (22.6%) |
| Reviews with emojis | 1,095 (21.9%) |
| Reviews with a seller reply | 1,391 (27.8%) |
| Duplicate review texts | 0 |

## Weak labels

| Label | Reviews | Percentage | Median length (words) |
|---|---|---|---|
| positive | 4,237 | 84.7% | 10 |
| neutral | 218 | 4.4% | 14 |
| negative | 545 | 10.9% | 17 |

## Language groups

| Group | Reviews | Percentage |
|---|---|---|
| english | 2,254 | 45.1% |
| bangla | 1,927 | 38.5% |
| banglish | 503 | 10.1% |
| code_mixed | 316 | 6.3% |

## Main categories

| Category | Reviews | Percentage |
|---|---|---|
| Health & Beauty | 1,042 | 20.8% |
| Home & Lifestyle | 587 | 11.7% |
| Electronics Device | 584 | 11.7% |
| Groceries | 487 | 9.7% |
| Electronic Accessories | 394 | 7.9% |
| Men's & Boys' Fashion | 363 | 7.3% |
| Watches, Bags, Jewellery | 332 | 6.6% |
| Women's & Girls' Fashion | 308 | 6.2% |
| TV & Home Appliances | 297 | 5.9% |
| Sports & Outdoors | 249 | 5.0% |
| Mother & Baby | 247 | 4.9% |
| Automotive & Motorbike | 110 | 2.2% |

## Language group by label (%)

| lang_group   |   negative |   neutral |   positive |
|:-------------|-----------:|----------:|-----------:|
| bangla       |       13.6 |       4.3 |       82.1 |
| banglish     |        8.2 |       5.2 |       86.7 |
| code_mixed   |       13.3 |       4.7 |       82   |
| english      |        8.8 |       4.2 |       87   |
