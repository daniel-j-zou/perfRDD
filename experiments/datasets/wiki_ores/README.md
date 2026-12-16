# Wikipedia edits flagged as damaging (waiting for the author's download)

Chosen by the author on 2026-12-16 ("both"), from `../BINARY_OUTCOME_DATASETS_20261216.md`.

| Field | Value |
|---|---|
| **Q** | probability that an edit is damaging, from the ORES model at the time of the edit (0-1) |
| **Threshold** | three lines per language edition ("maybe", "likely", "very likely damaging"), set by the platform, changed over time |
| **Treatment** | a colored flag on the edit, applied if and only if the score is above the line |
| **Y** | edit undone by someone else within 48 hours |
| **X** | known from the paper: registered or not, has a user page, language edition. The rest is not known until the file is opened |
| **n** | 14.2, 2.3 and 0.4 million edits within 0.03 of the three lines, 23 editions, January 2019 - March 2020; a sample stratified by outcome is the smaller file |
| **Source** | TeBlunthuis, Hill and Halfaker (2021), [doi:10.1145/3449130](https://doi.org/10.1145/3449130); data [doi:10.7910/DVN/E0RYJ4](https://doi.org/10.7910/DVN/E0RYJ4), CC0 |

## Getting the data (author)

The archive answers scripts with an empty page (checked 2026-12-16), so this is a browser download,
no account needed. From <https://doi.org/10.7910/DVN/E0RYJ4> save into `data/raw/`:

1. `cutoff_revisions_sample.csv` (1.4 GB)
2. `historical_thresholds.tab`
3. `threshold_strata_counts.tab`

Choose "Original File Format" for the two `.tab` files if it is offered; either works. Leave
`cutoff_revisions_2periods.csv.gz.part1` and `.part2` (4.6 GB) until the sample is checked.

## First checks

    python -m experiments.datasets.wiki_ores.inspect_files

prints the columns, the range of every column that looks like a score, and what the outcome and the
strata look like. It decides four things before a loader is written:

1. **Range of the score.** The paper uses only edits within 0.03 of a line. If the file stops
   there, each line can be moved only a little, and the effect farther away has to come from
   editions whose lines sit elsewhere.
2. **Covariates**, and how much of the score they explain.
3. **Weights.** The sample takes up to 5,000 edits per combination of edition, editor type and
   outcome, so unweighted shares of undone edits mean nothing.
4. **Bots** that act on high scores could add a jump at the top line.
