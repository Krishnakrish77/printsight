.PHONY: install lint format typecheck test check train app

install:
	uv sync --extra dev --extra app

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy src

test:
	uv run pytest

check: lint typecheck test

train:
	uv run python scripts/build_model.py

app:
	uv run streamlit run app/streamlit_app.py
