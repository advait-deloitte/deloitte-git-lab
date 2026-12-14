# Live Anthropic Run Evidence

- Date: 2026-12-14
- Provider: Anthropic
- Model: pinned Claude Haiku snapshot configured in `.env`
- Run ID: `664c84e5-9ac8-459c-b7d9-5bde6ad1a1f8`
- Intent: `Which product sold the most?`
- Input files: `data/landing/products.csv`, `data/landing/sales.csv`

## Confirmed stages

- API authentication: `API_OK`
- Bronze STTM generated and approved
- Bronze Parquet outputs generated
- Silver STTM generated and approved
- Silver Parquet outputs generated
- Gold STTM generated and approved
- Gold Parquet output generated
- Reporter agent completed
- Pipeline status: `completed`

## Evidence

- End-to-end demo video: `docs/medallion_pipeline_demo.mp4`
- Video duration: `00:04:00.03`
- Live HTML report: `docs/live_demo_report.html`
- Gold output: `data/gold_layer/gold_analysis__664c84e5.parquet`
- Report output: `reports/report_664c84e5-9ac8-459c-b7d9-5bde6ad1a1f8.html`

The API key was not included in this repository or in this evidence file.
