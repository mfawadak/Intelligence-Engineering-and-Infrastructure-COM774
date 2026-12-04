"""Data tests: the cleaning step must produce valid, leak-free incident rows."""

from incident_sla.preprocess import LEAKAGE_COLS, preprocess

from conftest import N_INCIDENTS


def test_one_row_per_incident(clean_data):
    assert clean_data["number"].is_unique


def test_impossible_records_removed(clean_data):
    assert "INC0000000" not in set(clean_data["number"])
    assert len(clean_data) == N_INCIDENTS - 1
    assert (clean_data["resolution_hours"] >= 0).all()


def test_question_marks_are_not_left_as_values(clean_data):
    text_cols = clean_data.select_dtypes(include="object").columns
    assert not (clean_data[text_cols] == "?").any().any()


def test_mostly_empty_columns_dropped(clean_data):
    for col in ["cmdb_ci", "problem_id", "rfc", "vendor", "caused_by"]:
        assert col not in clean_data.columns


def test_leakage_columns_removed(clean_data):
    assert not set(LEAKAGE_COLS) & set(clean_data.columns)


def test_no_missing_values_in_categorical_columns(clean_data):
    text_cols = clean_data.select_dtypes(include="object").columns
    assert clean_data[text_cols].isna().sum().sum() == 0


def test_target_is_inverse_of_made_sla(clean_data):
    assert ((clean_data["sla_breach"] == 1) == (~clean_data["made_sla"])).all()


def test_preprocess_writes_stratified_split(raw_log, tmp_path):
    raw_csv = tmp_path / "raw.csv"
    raw_log.to_csv(raw_csv, index=False)
    out = tmp_path / "processed"
    preprocess(raw_csv, out, test_size=0.25, seed=42)

    import pandas as pd
    train, test = pd.read_csv(out / "train.csv"), pd.read_csv(out / "test.csv")
    assert len(train) + len(test) == N_INCIDENTS - 1
    assert not set(train["number"]) & set(test["number"]), "an incident is in both train and test"
    assert abs(train["sla_breach"].mean() - test["sla_breach"].mean()) < 0.1
