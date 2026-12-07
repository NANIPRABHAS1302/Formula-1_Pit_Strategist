.PHONY: setup data train rl test backend frontend lint clean

PYTHON ?= .venv/Scripts/python
PIP ?= .venv/Scripts/pip

setup:
	$(PIP) install -r backend/requirements.txt
	cd frontend && npm install

data:
	PYTHONPATH=backend $(PYTHON) -m src.data.build_dataset

train:
	PYTHONPATH=backend $(PYTHON) -m src.models.train_all

rl:
	PYTHONPATH=backend $(PYTHON) -m src.rl.train_ppo

test:
	PYTHONPATH=backend $(PYTHON) -m pytest backend/tests -v

backend:
	PYTHONPATH=backend $(PYTHON) -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	cd frontend && npm run dev

build-frontend:
	cd frontend && npm run build

clean:
	rm -rf backend/models/*.joblib backend/models/*.zip data/processed/*.parquet frontend/.next
