# Export the hotel reviews with the same train/test splits used by the fastText
# baselines in hotel-reviews-sentiment-beto, so both projects are scored on the
# same test reviews.
#
# Run from the hotel-reviews-sentiment-beto project folder, where
# data/evaluacion.RData lives:
#   source("path/to/export_reviews.R")
# It writes data/reviews_splits.csv in that folder.

library(dplyr)

load(here::here("data", "evaluacion.RData"))

stratified_index <- function(y, seed = 213) {
  set.seed(seed)
  as.vector(caret::createDataPartition(y = y, times = 1, p = 0.8, list = FALSE))
}

out <- reviews %>%
  mutate(
    id = row_number(),
    review = paste(title, review_text),
    rating = as.integer(as.character(rating)),
    sentiment = case_when(rating < 3 ~ "negative", rating == 3 ~ "neutral", TRUE ~ "positive")
  )

# Three-class split: same call as split2 in text-mining-sentiment.Rmd
idx3 <- stratified_index(factor(out$sentiment, levels = c("negative", "neutral", "positive")))
out$split_3class <- ifelse(seq_len(nrow(out)) %in% idx3, "train", "test")

# Binary split: same call as split3, on the reviews without neutral ones
bin_rows <- which(out$sentiment != "neutral")
idx2 <- stratified_index(factor(out$sentiment[bin_rows], levels = c("negative", "positive")))
out$split_binary <- NA_character_
out$split_binary[bin_rows] <- ifelse(seq_along(bin_rows) %in% idx2, "train", "test")

out <- select(out, id, review, rating, sentiment, split_3class, split_binary)
write.csv(out, here::here("data", "reviews_splits.csv"), row.names = FALSE, fileEncoding = "UTF-8")

print(table(out$sentiment, out$split_3class))
print(table(out$sentiment, out$split_binary, useNA = "ifany"))
