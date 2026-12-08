# Local Run Evidence

The repository includes a no-API local demo for a dependency and data-flow smoke test.

## Verified Environment

- Python virtual environment: `.venv`
- LangChain: `1.5.2`
- LangGraph: `1.2.24`
- LangChain Core: `1.9.2`
- Streamlit: `1.68.0`
- PyArrow: `26.0.0`
- DuckDB: `1.5.6`

## Verified Results

- Import chain: passed
- Streamlit HTTP response: `200`
- Streamlit local URL: `http://localhost:8501`
- Focused pytest suite: `8 passed`
- Bronze demo rows: `products=4`, `sales=5`
- Silver demo rows: `products=4`, `sales=5`
- Gold demo rows: `4`

## Reproduce the No-API Run

```powershell
python tools\run_local_demo.py
python -m pytest -q
streamlit run streamlit_app.py --server.port 8501 --server.headless true
```

The demo does not require an LLM API key; it exercises profiling, mapping, Bronze, Silver, Gold, DuckDB, and HTML report generation.
