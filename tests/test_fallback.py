from src.pipeline.fallback import ErrorLog, UnscoredReason, UnscoredRecord


def test_mark_unscored_records_call_id_reason_and_detail():
    log = ErrorLog()
    record = log.mark_unscored("123", UnscoredReason.RECORDING_NOT_FOUND, "data/recordings/run1/123.mp3 missing")

    assert isinstance(record, UnscoredRecord)
    assert record.call_id == "123"
    assert record.reason == UnscoredReason.RECORDING_NOT_FOUND
    assert "missing" in record.detail
    assert len(log) == 1
    assert log.records == [record]
    assert log.records is not log.records  # each call returns a fresh list, not the live one


def test_call_id_is_coerced_to_string():
    log = ErrorLog()
    log.mark_unscored(123, UnscoredReason.AUDIO_PREP_FAILED)
    assert log.records[0].call_id == "123"


def test_detail_defaults_to_empty_string():
    log = ErrorLog()
    log.mark_unscored("1", UnscoredReason.LLM_CALL_FAILED)
    assert log.records[0].detail == ""


def test_count_by_reason_tallies_each_reason_separately():
    log = ErrorLog()
    log.mark_unscored("1", UnscoredReason.RECORDING_NOT_FOUND)
    log.mark_unscored("2", UnscoredReason.RECORDING_NOT_FOUND)
    log.mark_unscored("3", UnscoredReason.LLM_CALL_FAILED)

    counts = log.count_by_reason()
    assert counts == {"recording_not_found": 2, "llm_call_failed": 1}


def test_to_rows_produces_dataframe_ready_dicts():
    log = ErrorLog()
    log.mark_unscored("1", UnscoredReason.LLM_RESPONSE_INVALID, "no score_breakdown")

    rows = log.to_rows()
    assert rows == [{"Id": "1", "UnscoredReason": "llm_response_invalid", "UnscoredDetail": "no score_breakdown"}]


def test_empty_log_has_zero_length_and_no_counts():
    log = ErrorLog()
    assert len(log) == 0
    assert log.count_by_reason() == {}
    assert log.to_rows() == []


def test_log_is_iterable_in_insertion_order():
    log = ErrorLog()
    log.mark_unscored("1", UnscoredReason.RECORDING_NOT_FOUND)
    log.mark_unscored("2", UnscoredReason.AUDIO_PREP_FAILED)
    assert [r.call_id for r in log] == ["1", "2"]
