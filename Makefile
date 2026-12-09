PY ?= python3

.PHONY: install test smoke experiment scale app spark-demo clean
install:
	$(PY) -m pip install -r requirements.txt
test:
	$(PY) -m pytest -q
smoke:            ## ~1 min sanity run on 3k synthetic papers
	$(PY) -m paperrec.experiment --config configs/smoke.yaml
experiment:       ## full offline run on 20k synthetic papers (~15-25 min, 2 cores)
	$(PY) -m paperrec.experiment --config configs/synthetic.yaml
real:             ## ogbn-arxiv run (after following README "Real data")
	$(PY) -m paperrec.experiment --config configs/ogbn_arxiv.yaml
scale:            ## 100k papers / 5M edges systems benchmark
	$(PY) scripts/scale_benchmark.py --n 100000 --edges 5000000
app:              ## web UI at http://127.0.0.1:8000 (uses tuned weights from the last experiment)
	$(PY) -m paperrec.app.server --config configs/synthetic.yaml
spark-demo:
	$(PY) scripts/spark_demo.py
clean:
	rm -rf results/test_tmp results/smoke .pytest_cache **/__pycache__
