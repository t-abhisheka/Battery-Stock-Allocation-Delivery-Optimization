import pandas as pd

from src.csv_loader import load_call_log_csv

RAW_COLUMNS = [
    "Id", "Agent.", "CallerId.", "Call Time", "Hold Time", "Event", "Hotline",
    "Queue Name", "Start Time", "End Time", "Total Time", "Outgoing CLI",
]


def _write_raw_csv(path, rows: list[dict]) -> None:
    pd.DataFrame(rows, columns=RAW_COLUMNS).to_csv(path, index=False)


def _row(**overrides) -> dict:
    base = {
        "Id": "1",
        "Agent.": "1023",
        "CallerId.": "0771234567",
        "Call Time": "60",
        "Hold Time": "0",
        "Event": "CALL_COMPLETED",
        "Hotline": "1333",
        "Queue Name": "Sales",
        "Start Time": "2026-11-01 09:00:00",
        "End Time": "2026-11-01 09:01:00",
        "Total Time": "60",
        "Outgoing CLI": "",
    }
    base.update(overrides)
    return base


def test_start_and_end_time_are_parsed_as_datetime(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row()])
    df = load_call_log_csv(path)
    assert pd.api.types.is_datetime64_any_dtype(df["Start Time"])
    assert pd.api.types.is_datetime64_any_dtype(df["End Time"])


def test_date_and_time_columns_are_derived_from_start_time(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Start Time": "2026-11-05 14:37:22"})])
    df = load_call_log_csv(path)
    assert str(df.loc[0, "Date"]) == "2026-11-05"
    assert df.loc[0, "Time"] == "14:37"


def test_agent_and_callerid_columns_are_renamed_and_stringified(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Agent.": "1023", "CallerId.": "771234567"})])
    df = load_call_log_csv(path)
    assert "Agent." not in df.columns
    assert "CallerId." not in df.columns
    assert df.loc[0, "Agent"] == "1023"
    assert df.loc[0, "CallerId"] == "771234567"


def test_agent_float_like_values_are_coerced_to_integer_strings(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Agent.": "1023.0"})])
    df = load_call_log_csv(path)
    assert df.loc[0, "Agent"] == "1023"


def test_non_numeric_agent_and_callerid_default_to_zero(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Agent.": "N/A", "CallerId.": "unknown"})])
    df = load_call_log_csv(path)
    assert df.loc[0, "Agent"] == "0"
    assert df.loc[0, "CallerId"] == "0"


def test_total_time_is_converted_to_int(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Total Time": "125"})])
    df = load_call_log_csv(path)
    assert df.loc[0, "Total Time"] == 125
    assert pd.api.types.is_integer_dtype(df["Total Time"])


def test_non_numeric_total_time_defaults_to_zero(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(path, [_row(**{"Total Time": "N/A"})])
    df = load_call_log_csv(path)
    assert df.loc[0, "Total Time"] == 0


def test_multiple_rows_are_all_normalized(tmp_path):
    path = tmp_path / "raw.csv"
    _write_raw_csv(
        path,
        [
            _row(Id="1", **{"Agent.": "1001", "Total Time": "30"}),
            _row(Id="2", **{"Agent.": "1002", "Total Time": "45", "Event": "MISSED"}),
        ],
    )
    df = load_call_log_csv(path)
    assert len(df) == 2
    assert list(df["Agent"]) == ["1001", "1002"]
    assert list(df["Event"]) == ["CALL_COMPLETED", "MISSED"]
