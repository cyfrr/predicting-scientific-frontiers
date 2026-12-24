# Predicting Scientific Frontiers using Temporal Hypergraphs

Website: https://cyfrr.github.io/predicting-scientific-frontiers/

An interactive atlas of research forecasts for five fields: breast cancer, Alzheimer's disease, public health,
astronomy and machine learning. Each prediction is a set of four concepts expected to appear together in a paper the
following year, made only from earlier papers, and checked against the papers that really appeared.

## Contents
- `index.html`, `grow.js`, `takeoff.js`: the website (static; no build step).
- `data/<field>_<year>.json`: the forecast for one field and year: concepts, the scored list, the concept map.
- `data/<field>_<year>_papers.json`: the papers of that year with their concepts and the prediction that matched each.
- `data/impact.json`: worked examples of single predictions and the studies they named.
- Fields: `br` breast cancer, `alz` Alzheimer's disease, `ph` public health, `astro` astronomy, `ml` machine learning.
  Years 2017, 2018, 2019 (2019 held out), 2025, and 2026 (forecast made from papers up to 2025).
- The "How often it is right" tab gives the main-list results for 2025 and 2026 so far. Machine learning was corrected on
  December 24, 2026 (a fixed list-length limit was removed); the note there gives the earlier numbers.
- For 2025 and 2026 the page shows the main list, cut at its best length (highest F1 of papers named and predictions that
  came true). That length is worked out from the year's own papers; the results at the length set in advance are printed
  beside it. Results for 2017 to 2019 use list lengths set from earlier years only.
- `code/`: the scripts that produce the forecasts and the site data:
  - `cover.py`, `triplemodel.py`: the learned model over concept triples and the greedy cover that builds the list
  - `velocity.py`, `growth_net.py`, `rise_fall_ctx.py`: concepts that rise or fade (history plus hypergraph context)
  - `site_export.py`, `site_growth.py`, `rf_export.py`: export to the JSON files above

To view locally: `python -m http.server` in this folder, then open http://localhost:8000.
