PYTHON ?= python3
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=3
export YOLO_CONFIG_DIR=$(CURDIR)/.cache/yolo
export MPLCONFIGDIR=$(CURDIR)/.cache/mpl
export YOLO_OFFLINE=true

.PHONY: all full perception fit demo tests example
all: tests example
full:
	$(PYTHON) detector.py
	$(PYTHON) language.py
	$(MAKE) perception
perception:
	$(PYTHON) observe.py
	$(MAKE) fit
fit:
	$(PYTHON) evaluate.py
	$(PYTHON) stress.py
	$(PYTHON) figure.py
	$(MAKE) demo
demo:
	$(PYTHON) demo.py
tests:
	$(PYTHON) -m pytest -q
example:
	$(PYTHON) predict.py --scene 5 --masque 4
