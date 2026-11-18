import csv
import json
import sqlite3
from datetime import date

import pytest

from ingestion.__main__ import main
from ingestion.m5 import CALENDAR_FILE, SALES_FILE, load_batch
from ingestion.synthetic import generate


def change_cell(path, row, column, value):
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.reader(source))
    rows[row][rows[0].index(column)] = value
    with path.open("w", newline="", encoding="utf-8") as target:
        csv.writer(target).writerows(rows)


def test_normalizes_observations_and_preserves_future_calendar(tmp_path):
    generate(tmp_path, ["CA_1"], sales_days=14)
    batch = load_batch(tmp_path, ["CA_1"], 2, 7, date(2024, 1, 10), date(2024, 1, 14))
    assert [row[1] for row in batch["series"]] == ["SYNTH_03", "SYNTH_02"]
    assert len(batch["sales"]) == 10
    assert batch["sales"][0][2] == "2024-01-10"
    assert batch["calendar"][-1][1] == "2024-01-21"
    assert batch["quality"]["missing_price_days"] == 0


@pytest.mark.parametrize(("filename", "row", "column", "value", "message"), [
    (CALENDAR_FILE, 2, "date", "2024-01-01", "duplicate date"),
    (CALENDAR_FILE, 1, "snap_CA", "2", "SNAP flags"),
    (SALES_FILE, 1, "d_1", "-1", "expected integer"),
    (SALES_FILE, 1, "d_1", "", "missing identifier"),
])
def test_rejects_invalid_data(tmp_path, filename, row, column, value, message):
    generate(tmp_path, ["CA_1"], sales_days=14)
    change_cell(tmp_path / filename, row, column, value)
    with pytest.raises(ValueError, match=message):
        load_batch(tmp_path, ["CA_1"], 2, 7)


def test_cli_upserts_batches_and_audits_failed_runs(tmp_path, monkeypatch):
    database = tmp_path / "test.sqlite"
    cli = ["ingestion", "--source", "synthetic", "--local-db", str(database)]
    for start, end in [
        ("2024-01-01", "2024-01-03"), ("2024-01-01", "2024-01-03"),
        ("2024-01-03", "2024-01-05"),
    ]:
        monkeypatch.setattr("sys.argv", [*cli, "--start", start, "--end", end])
        assert main() == 0
    monkeypatch.setattr("sys.argv", [*cli, "--start", "2030-01-01"])
    assert main() == 1

    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM sales").fetchone() == (40,)
        reports = connection.execute("SELECT status, report FROM ingestion_runs ORDER BY started_at").fetchall()
    assert [status for status, _ in reports] == ["succeeded"] * 3 + ["failed"]
    assert json.loads(reports[0][1])["batch_rows"]["sales"] == 24
    assert "no observed sales dates" in json.loads(reports[-1][1])["error"]
