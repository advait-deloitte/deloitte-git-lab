import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import pandas as pd
import plotly.express as px

from agents.bronze_agent import ingest_bronze
from agents.gold_agent import materialize_gold
from agents.silver_agent import cleanse_silver
from agents.sttm_generator import _bronze_rules, _gold_rules, _silver_rules
from core.config import BRONZE_DIR, GOLD_DIR, PROFILES_DIR, REPORTS_DIR, SILVER_DIR, STTM_DIR
from core.state import PipelineState


def _save_profile(profile_path: str, files: list[str]) -> None:
    profile_files = []
    semantic_meanings = {}
    join_keys = []
    quality_notes = []

    for file_name in files:
        frame = pd.read_csv(file_name)
        columns = []
        for column in frame.columns:
            series = frame[column]
            values = series.dropna().head(5).tolist()
            column_profile = {
                "name": column,
                "dtype": str(series.dtype),
                "null_count": int(series.isna().sum()),
                "null_percent": round(series.isna().mean() * 100, 2),
                "unique_count": int(series.nunique(dropna=True)),
                "sample_values": values,
                "semantic_meaning": "identifier or retail measure/dimension",
            }
            columns.append(column_profile)
            if column_profile["null_percent"] >= 20:
                quality_notes.append(f"{Path(file_name).name}.{column} has {column_profile['null_percent']}% null values.")
        profile_files.append({
            "path": str(Path(file_name).resolve()),
            "name": Path(file_name).name,
            "row_count": len(frame),
            "column_count": len(frame.columns),
            "duplicate_rows": int(frame.duplicated().sum()),
            "columns": columns,
        })
        semantic_meanings[Path(file_name).name] = {
            column["name"]: column["semantic_meaning"] for column in columns
        }

    shared = set.intersection(*(set(frame.columns) for frame in (pd.read_csv(path) for path in files)))
    join_keys = sorted(column for column in shared if column.endswith("_id") or column == "id")
    profile = {
        "run_id": "local-demo",
        "business_intent": "Which product sold the most?",
        "files": profile_files,
        "semantic_meanings": semantic_meanings,
        "join_keys": join_keys,
        "quality_notes": quality_notes,
    }
    Path(profile_path).write_text(json.dumps(profile, indent=2), encoding="utf-8")


def run() -> dict:
    landing = Path("data/landing")
    files = [str((landing / "products.csv").resolve()), str((landing / "sales.csv").resolve())]
    run_id = "local-demo"

    for directory in (PROFILES_DIR, STTM_DIR, BRONZE_DIR, SILVER_DIR, GOLD_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    profile_path = str(PROFILES_DIR / "profile_local_demo.json")
    _save_profile(profile_path, files)

    state = PipelineState(
        run_id=run_id,
        status="initialized",
        uploaded_files=files,
        business_intent="Which product sold the most?",
        profile_path=profile_path,
        sttm_bronze_path="",
        sttm_silver_path="",
        sttm_gold_path="",
        bronze_output_paths=[],
        silver_output_paths=[],
        gold_output_paths=[],
        report_path="",
    )

    bronze_rules = STTM_DIR / "sttm_bronze_local-demo.csv"
    pd.DataFrame(_bronze_rules(state), columns=[
        "layer", "source_file", "source_table", "source_col", "target_table", "target_col",
        "data_type", "transformation_logic", "null_handling", "aggregation", "group_by",
    ]).to_csv(bronze_rules, index=False)
    bronze_paths = ingest_bronze(files, str(bronze_rules), run_id)
    state.bronze_output_paths = bronze_paths

    silver_rules = STTM_DIR / "sttm_silver_local-demo.csv"
    pd.DataFrame(_silver_rules(state), columns=[
        "layer", "source_file", "source_table", "source_col", "target_table", "target_col",
        "data_type", "transformation_logic", "null_handling", "aggregation", "group_by",
        "join_key", "join_type", "business_intent",
    ]).to_csv(silver_rules, index=False)
    silver_paths = cleanse_silver(bronze_paths, str(silver_rules), run_id)
    state.silver_output_paths = silver_paths

    gold_rules = STTM_DIR / "sttm_gold_local-demo.csv"
    pd.DataFrame(_gold_rules(state), columns=[
        "layer", "source_file", "source_table", "source_col", "target_table", "target_col",
        "data_type", "transformation_logic", "null_handling", "aggregation", "group_by",
        "join_key", "join_type", "business_intent",
    ]).to_csv(gold_rules, index=False)
    gold_paths = materialize_gold(silver_paths, str(gold_rules), run_id)

    connection = duckdb.connect(database=":memory:")
    gold_frames = {}
    for index, path in enumerate(gold_paths, start=1):
        table_name = f"gold_{index}"
        gold_frames[table_name] = pd.read_parquet(path)
        connection.register(table_name, gold_frames[table_name])

    available_tables = list(gold_frames)
    table_name = available_tables[0]
    frame = gold_frames[table_name]
    quantity_columns = [column for column in frame.columns if "quantity" in column.casefold()]
    product_columns = [column for column in frame.columns if "product" in column.casefold()]
    sql = f"SELECT * FROM {table_name} LIMIT 20"
    result = connection.execute(sql).fetchdf()

    fig = px.bar(result, x=product_columns[0] if product_columns else frame.columns[0], y=quantity_columns[0] if quantity_columns else result.select_dtypes("number").columns[0])
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

    report_path = REPORTS_DIR / "report_local_demo.html"
    report_path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Local Demo Report</title></head><body>"
        f"<h1>Local Demo Report</h1><h2>Business question</h2><p>Which product sold the most?</p>"
        f"<h2>SQL</h2><pre>{sql}</pre><h2>Results</h2>{result.to_html(index=False)}{chart_html}</body></html>",
        encoding="utf-8",
    )
    connection.close()

    summary = {
        "run_id": run_id,
        "profile_path": profile_path,
        "bronze_output_paths": bronze_paths,
        "silver_output_paths": silver_paths,
        "gold_output_paths": gold_paths,
        "report_path": str(report_path),
        "row_counts": {path: len(pd.read_parquet(path)) for path in bronze_paths + silver_paths + gold_paths},
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
