# Contributing to MLIPTune

Start with a clean virtual environment in a checkout. Use Python 3.12 for the documentation.

```sh
python -m pip install -e "." -r requirements-docs.txt matplotlib
python -m unittest discover -s tests -v
python tools/check_docs.py
```

Include a minimal reproducer and the expected units, sign convention and tolerance for numerical changes. Use synthetic fixtures or redistributable data with attribution. Keep weights, private paths and research logs out of pull requests. Describe which engines and hardware you actually tested.

Update both languages together. Edit the unexecuted notebooks in `docs/notebooks/`. Pair English and Chinese Markdown cells using `metadata.lang` and matching heading IDs. Share Python cells across languages. The strict build executes each notebook in a fresh directory and generates both pages, figures and downloads. Examples run offline in CI and must never launch external calculations or fetch weights. Document any additional setup for manual runs in the [guide](https://wangchr1617.github.io/MLIPTune/).
