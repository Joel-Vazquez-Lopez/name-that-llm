# Kaggle mirror

`notebooks/<slug>/`: source and `kernel-metadata.json` of every notebook on the Kaggle account `joelvazquezlop`
for this competition, as pulled on 24 Dec 2026 (`kaggle kernels pull -m`). Three verbatim copies of public
pipelines are not included (see `.gitignore`). `logs/<slug>.log`: the last committed run log, where Kaggle kept
one. Outputs (adapters, predictions) stay on Kaggle. The map of all of it is `../EXPERIMENT_MAP.md`.
