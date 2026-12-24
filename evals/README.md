# Evaluations

## Finding reused text

`origins_eval.py` tests `agent/origins.py` on Reuters-21578 (ApteMod), a collection of real 1987 news stories. Thresholds were chosen on the training split. These results are from the test split.

| Case | This tool | Usual near-duplicate rule |
|---|---|---|
| Another story quoting 1 sentence | 94.0% | 0.0% |
| Another story quoting 2 sentences | 99.8% | 0.0% |
| Reprint, 5% of words changed | 100.0% | 64.8% |
| Reprint, 10% of words changed | 100.0% | 3.5% |
| Reprint, 20% of words changed | 89.0% | 0.0% |
| Reprint, 30% of words changed | 49.8% | 0.0% |

There are 400 cases per row. The usual rule compares 5-word sequences and needs a Jaccard similarity of at least 0.6. It is built to find near-identical pages, so it isn't expected to find quotes.

**False alarms:** of 5,983 pairs of different stories on the same topic, 49 (0.82%) were linked. Reading them showed that most really do reuse text, such as a background paragraph or the same quote. The rest matched on job titles, stock phrases or table headings.

### What this doesn't show

- The reuse cases are constructed: sentences pasted into other stories, and words swapped at random. Real rewriting is less random.
- Copies reworded by a person or an AI model weren't tested. Text matching is expected to miss them.
- All stories come from one agency in one year.

### Run it

The corpus isn't included. With NLTK installed, `python -m nltk.downloader reuters` downloads it as `corpora/reuters.zip` in your NLTK data folder. Unzip it, then:

```bash
python evals/origins_eval.py path/to/reuters
python evals/origins_eval.py path/to/reuters --show 20   # read flagged pairs yourself
```

## Checking claims

`claims_eval.py` compares the checker with labels in `claims.json`: each claim is supported, partial, contradicted or not found on its page. The prompt was adjusted on 28 claims from 4 pages. These results are from 32 other claims on 4 other pages, each judged 3 times.

| Prompt | Model | Same as the label | Bad claims passed as supported | Good claims not marked supported |
|---|---|---|---|---|
| First version | `gpt-4o-mini` | 73% | 9 of 60 | 8 of 36 |
| First version | `gpt-5.4-mini` | 71% | 11 of 60 | 6 of 36 |
| Current | `gpt-4o-mini` | 75% | 2 of 60 | 10 of 36 |
| Current | `gpt-4o` | 86% | 3 of 60 | 9 of 36 |
| Current | `gpt-5.4-mini` (default) | 92% | 0 of 60 | 3 of 36 |

The first version asked for a verdict and then a quote. The current one asks for the quote and a comparison first, and the verdict last. Results move a little between runs: a second run of the default got 94%.

### What this doesn't show

- An AI assistant wrote the claims and labels, and nobody has reviewed them yet. Some calls between "partial" and "contradicted" are open to argument.
- The set is small, and the claims were written to be tricky. Real reports have a different mix.
- All pages are short web articles in English.

### Run it

`claims.json` has only the claims, labels and page addresses. The script downloads the pages the first time and keeps them in the file you name. Pages can change, which can make a label wrong.

```bash
python evals/claims_eval.py --pages pages.json
python evals/claims_eval.py --pages pages.json --model gpt-4o --show   # print each disagreement
```
