# Predicting Scientific Frontiers using Temporal Hypergraphs

Website: https://cyfrr.github.io/predicting-scientific-frontiers/

Which ideas will researchers bring together next year? This project answers before the papers exist. It reads the papers of
a field, links the concepts they share, and names the combinations expected next. Each prediction is a set of four concepts,
made only from earlier papers and checked against the papers that really appeared. The predictions for 2027 are locked
and published on Zenodo with their scoring rules and a time stamp: [doi.org/10.5281/zenodo.25764810](https://doi.org/10.5281/zenodo.25764810).

From papers up to 2017 alone it ranks abemaciclib third of 1,470 breast cancer topics to rise, when 11 papers in the sample mentioned
it. In 2025 a trial of 5,637 patients showed that the drug saves lives in early breast cancer
([results](https://investor.lilly.com/news-releases/news-release-details/lillys-verzenior-abemaciclib-increases-overall-survival-hr-her2)).
Money that follows such a signal early can bring the next result years closer.

Five fields so far: breast cancer, Alzheimer's disease, public health, astronomy and machine learning.

## Investing in where research is going
If the direction of research can be forecast, it can be invested in ahead of time. The return is the incentive. The aim is not
to turn research into a commodity, but to bring its future closer by paying for it sooner.

![Growth of $1,000 in the forecast portfolio and in the S&P 500, April 2018 to December 2026](data/growth.svg)

In a test on past data the portfolio grew 19.8% a year from April 2018 to December 2026, against 14.6% for the S&P 500 with
dividends. Half the money goes to companies that sell a rising concept, half to companies that supply what it uses up. They are
held for the long run. The full procedure, with how to read the result, is in [INVESTING.md](INVESTING.md). It draws on
the concepts of all five fields. The rules were set with these years already known. Research, not investment advice.

## Contents
- `index.html`, `style.css`, `app.js`, `takeoff.js`: the website (static; no build step).
- `data/<field>_2027_list.json`, `_spec.json`, `_concepts.json`: the locked forecast for 2027 (main list, specific list, concepts expected to rise or fade); `_ideas.json`: readable names and repeats, for display only.
- `data/<field>_<year>.json`: the forecast for one field and year: concepts, the scored list, the concept map.
- `data/<field>_<year>_papers.json`: the papers of that year with their concepts and the prediction that matched each.
- `data/<field>_past_calls.json`: concepts called to rise or fade at the end of 2018 to 2021, with their papers per year.
- `data/growth.json`, `growth.svg`: the portfolio and the S&P 500, month by month.
- `INVESTING.md`: the investing procedure, step by step.
- `data/impact.json`: worked examples of single predictions and the studies they named.
- Fields: `br` breast cancer, `alz` Alzheimer's disease, `ph` public health, `astro` astronomy, `ml` machine learning.
  Years 2017, 2018, 2019 (2019 held out), 2025, and 2026 (forecast made from papers up to 2025).
- The "Track record" tab gives the main-list results for 2025 and 2026 so far. Machine learning was corrected on
  December 24, 2026 (a fixed list-length limit was removed).
- For 2025 and 2026 the page shows the main list, cut at its best length (highest F1 of papers named and predictions that
  came true). That length is worked out from the year's own papers; the results at the length set in advance are printed
  beside it. Results for 2017 to 2019 use list lengths set from earlier years only.
- `code/`: the scripts that produce the forecasts and the site data:
  - `cover.py`, `triplemodel.py`: the learned model over concept triples and the greedy cover that builds the list
  - `velocity.py`, `growth_net.py`, `rise_fall_ctx.py`: concepts that rise or fade (history plus hypergraph context)
  - `site_export.py`, `site_growth.py`, `rf_export.py`: export to the JSON files above

To view locally: `python -m http.server` in this folder, then open http://localhost:8000.
