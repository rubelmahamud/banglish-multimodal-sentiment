# Balanced 12,000-review subset: summary

Made by `src/dataset_stats.py` from `data/dataset_balanced.csv`.

## Overview

| Item | Value |
|---|---|
| Total reviews | 12,000 |
| Unique products | 7,571 |
| Product categories | 535 sub-categories under 12 main categories |
| Total images | 23,343 (1 to 6 per review) |
| Reviews with more than one image | 6,146 (51.2%) |
| Review dates | March 2019 to April 2024 |
| Average review length | 18.9 words (median 14) |
| Very short reviews (5 words or fewer) | 1,856 (15.5%) |
| Reviews with emojis | 2,305 (19.2%) |
| Reviews with a seller reply | 3,364 (28.0%) |
| Duplicate review texts | 0 |

## Weak labels

| Label | Reviews | Percentage | Median length (words) |
|---|---|---|---|
| positive | 4,000 | 33.3% | 11 |
| neutral | 4,000 | 33.3% | 14 |
| negative | 4,000 | 33.3% | 17 |

## Language groups

| Group | Reviews | Percentage |
|---|---|---|
| english | 5,037 | 42.0% |
| bangla | 4,969 | 41.4% |
| banglish | 1,112 | 9.3% |
| code_mixed | 882 | 7.3% |

## Main categories

| Category | Reviews | Percentage |
|---|---|---|
| Health & Beauty | 2,268 | 18.9% |
| Home & Lifestyle | 1,677 | 14.0% |
| Groceries | 1,599 | 13.3% |
| Electronics Device | 1,311 | 10.9% |
| Watches, Bags, Jewellery | 1,155 | 9.6% |
| Men's & Boys' Fashion | 778 | 6.5% |
| Electronic Accessories | 771 | 6.4% |
| Women's & Girls' Fashion | 657 | 5.5% |
| Mother & Baby | 632 | 5.3% |
| Sports & Outdoors | 495 | 4.1% |
| TV & Home Appliances | 398 | 3.3% |
| Automotive & Motorbike | 259 | 2.2% |

## Language group by label (%)

| lang_group   |   negative |   neutral |   positive |
|:-------------|-----------:|----------:|-----------:|
| bangla       |       36.2 |      34.7 |       29.1 |
| banglish     |       22.2 |      37   |       40.8 |
| code_mixed   |       41.4 |      29.7 |       28.9 |
| english      |       31.5 |      31.8 |       36.6 |
