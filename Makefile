PY ?= python3

.PHONY: setup data test reproduce predictions all
setup:
	$(PY) -m pip install -r requirements.txt pytest
data:
	$(PY) -c "from exit_signal import data; p=data.fetch(); print('ok, matches pinned snapshot', data.sha256(p)[:12])"
test:
	$(PY) -m pytest -q -p no:cacheprovider
reproduce:
	$(PY) -m exit_signal.evaluate
	$(PY) -m exit_signal.figures
	$(PY) -m exit_signal.export
predictions:
	$(PY) -m exit_signal.predict_batch "Fall 2026"
all: data test reproduce
