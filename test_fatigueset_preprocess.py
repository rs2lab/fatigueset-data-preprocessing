"""Tests on a tiny synthetic FatigueSet session: python -m pytest -q"""
import pandas as pd
import pytest

import fatigueset_preprocess as fp

START = 1_000_000          # start_experiment, ms
SENSORS = START + 20_000   # sensors start 20 s later, as in the dataset


def write(path, text):
    path.write_text(text)


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "fatigueset"
    write_root = root / "01"
    (root / "01").mkdir(parents=True)
    # the dataset's metadata.csv starts with a byte order mark
    write(root / "metadata.csv", "\ufeffparticipant_id,low_session,medium_session,high_session\n01,03,01,02\n")
    for session, scores in (("01", (10, 30, 50)), ("02", (40, 40, 40)), ("03", (20, 20, 20))):
        s = write_root / session
        s.mkdir()
        write(s / "exp_markers.csv", f"utcTime,eventMarker\n{START},start_experiment\n")
        # reports answered at 70, 130 and 190 s after start_experiment: 50, 110 and 170 s on the sensors' clock
        rows = "".join(f"{k},0,{t},0,0,{v}\n" for k, (t, v) in enumerate(zip((70, 130, 190), scores)))
        write(s / "exp_fatigue.csv", "measurementNumber,physicalFatigueAnswerTime,mentalFatigueAnswerTime,"
                                     "fatigueSurveySubmissionTime,physicalFatigueScore,mentalFatigueScore\n" + rows)
        ts = range(SENSORS, SENSORS + 200_000, 1000)
        temp = [str(36.0)] * len(ts)
        temp[5] = "0.0.915"                       # the dataset's kind of corrupted value
        write(s / "wrist_skin_temperature.csv", "timestamp,temp\n" + "".join(f"{t},{v}\n" for t, v in zip(ts, temp)))
        write(s / "chest_physiology_summary.csv",
              "timestamp,hr,br,posture,hr_confidence,hrv,is_hr_unreliable,is_br_unreliable,is_hrv_unreliable\n"
              + "".join(f"{t},{60 if t < SENSORS + 100_000 else 200},15,0,100,65535,"
                        f"{0 if t < SENSORS + 100_000 else 1},0,0\n" for t in ts))
    return root


def session(data, sid, **kw):
    return fp.load_session(str(data / "01"), sid, window_secs=10, metadata=fp.read_metadata(str(data)), **kw)


def test_windows_start_at_the_first_sensor_sample(data):
    df = session(data, "01", drop_first_30_secs=False)
    assert df["from_start_timestamp_secs"].iloc[0] == 0


def test_reports_are_placed_on_the_sensors_clock(data):
    df = session(data, "01", drop_first_30_secs=False).set_index("from_start_timestamp_secs")
    # the person's median over all sessions is 30: only 01's third report (50, from 110 s on) is above it
    assert df.loc[100, "psycho_fatigue"] == 0 and df.loc[110, "psycho_fatigue"] == 1
    assert df.loc[190, "psycho_fatigue"] == 1          # the last report holds to the session's end


def test_the_within_session_label_compares_with_the_sessions_first_report(data):
    df = session(data, "01", drop_first_30_secs=False).set_index("from_start_timestamp_secs")
    assert df.loc[40, "psycho_fatigue_session"] == 0      # the first report's stretch is the reference
    assert df.loc[60, "psycho_fatigue_session"] == 1      # 30 > 10


def test_intensity_comes_from_the_metadata(data):
    assert session(data, "03")["activity_intensity"].eq("low").all()
    assert session(data, "02")["physio_fatigue"].eq(1).all()
    assert session(data, "01")["physio_fatigue"].isna().all()   # medium: neither low nor high


def test_a_corrupted_value_is_missing_not_fatal(data):
    df = session(data, "01", drop_first_30_secs=False)
    assert df["wrist_skin_temperature_temp_mean"].notna().all()


def test_derived_physiology_drops_unreliable_and_invalid_values(data):
    df = session(data, "01", drop_first_30_secs=False).set_index("from_start_timestamp_secs")
    assert df.loc[0, "chest_physiology_summary_hr_mean"] == 60
    assert pd.isna(df.loc[150, "chest_physiology_summary_hr_mean"])
    assert df["chest_physiology_summary_hrv_mean"].isna().all()


def test_the_first_30_s_can_be_kept_or_dropped(data):
    assert session(data, "01")["from_start_timestamp_secs"].min() > 30
    assert fp.parse_args(["--data_path=x", "--window_secs=5", "--data_save_dir=y",
                          "--no-drop_first_30_secs"]).drop_first_30_secs is False


def test_every_session_is_processed(data, tmp_path):
    failed = fp.process_all(str(data), 10, str(tmp_path / "out"), num_cores=1)
    assert failed == [] and sorted(p.name for p in (tmp_path / "out" / "10s").iterdir()) == \
        ["01_01.csv", "01_02.csv", "01_03.csv"]


def test_the_reports_are_exported_on_the_sensors_clock(data, tmp_path):
    out = fp.write_reports(str(data), str(tmp_path))
    df = pd.read_csv(out, dtype={"participant_id": str, "session_id": str})
    first = df[(df.session_id == "01")].sort_values("measurement")
    assert first["t"].tolist() == [50, 110, 170]
    assert first["mental"].tolist() == [10, 30, 50] and first["intensity"].eq("medium").all()
    assert len(df) == 9
