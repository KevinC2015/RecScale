# Experiment Atlas

Interactive experiment analysis rebuilt from the October 23, 2026 logs.

- `index.html`, `app.js`, `data.js`: web page and its data.
- `experiment-atlas.html`: standalone offline page; download and open in a browser.
- `results.csv`: 1,308 completed final-test runs from 1,310 configurations.

The page preserves five datasets and two backbones. Checkpoints and grouped configurations are selected by validation NDCG@10; displayed metrics are the corresponding test results. Two HSTU/ML-20M pure-loop runs (layer order, 4×2 and 4×4) have no final test result and are omitted rather than imputed.

Encoder and total parameter counts are reconstructed from previously supplied source/configuration; they are not measured from the new checkpoints. No multi-seed significance, standard FLOPs, or inference latency measurements are implied.

To preview from the repository root:

```bash
python3 -m http.server 8000 --directory docs/experiments
```

Then visit http://localhost:8000. No dependencies or build step are required.
