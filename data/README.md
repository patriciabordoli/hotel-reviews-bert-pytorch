# Data

The reviews are not included in this repository because they are not mine to redistribute.

`reviews_splits.csv` is created by [`scripts/export_reviews.R`](../scripts/export_reviews.R) from the data of [hotel-reviews-sentiment-beto](https://github.com/patriciabordoli/hotel-reviews-sentiment-beto): 13,241 Spanish reviews of hotels, hostels, guesthouses and campsites in Andalusia.

| Column | Description |
| --- | --- |
| `id` | Row number in the original data |
| `review` | Title and review text joined |
| `rating` | Stars, 1 (very bad) to 5 (very good) |
| `sentiment` | negative (1–2 stars), neutral (3) or positive (4–5) |
| `split_3class` | `train` or `test`: 80/20 split stratified by `sentiment`, seed 213 |
| `split_binary` | `train` or `test` for the negative-vs-positive task (stratified, seed 213); empty for neutral reviews |

The splits are the same ones used by the fastText models in the original project, so both are scored on the same test reviews. The notebook holds out a further 10% of each training set for validation.
