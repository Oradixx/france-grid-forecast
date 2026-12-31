import numpy as np
import pandas as pd
import pytest

from gridforecast import features


def test_hourly_index_is_continuous(grid):
    steps = grid.index.to_series().diff().dropna().unique()
    assert list(steps) == [pd.Timedelta(hours=1)]


def test_lags_only_use_data_available_at_issue_time(grid):
    f = features.build(grid)
    t = f.index[500]
    assert f.loc[t, 'lag_48h'] == grid['consumption_mw'].get(t - pd.Timedelta(hours=48))
    assert f.loc[t, 'lag_168h'] == grid['consumption_mw'].get(t - pd.Timedelta(hours=168))


def test_target_hours_follow_paris_days():
    assert len(features.target_hours('2026-03-28')) == 23   # spring forward on 29 March 2026
    assert len(features.target_hours('2026-10-24')) == 25   # fall back on 25 October 2026
    hours = features.target_hours('2026-06-29')
    assert hours[0] == pd.Timestamp('2026-06-29 22:00', tz='UTC')   # midnight in Paris (UTC+2)
    assert len(hours) == 24


def test_calendar_features():
    idx = pd.date_range('2026-05-13 22:00', periods=48, freq='h', tz='UTC')  # 14-15 May 2026 in Paris
    f = features.build(pd.DataFrame({'consumption_mw': 50000.0, 'temperature_c': 15.0}, index=idx))
    day = f.index.tz_convert('Europe/Paris').date
    assert f.loc[day == pd.Timestamp('2026-05-14').date(), 'is_holiday'].eq(1).all()   # Ascension (Thursday)
    assert f.loc[day == pd.Timestamp('2026-05-15').date(), 'is_bridge'].eq(1).all()    # the Friday "pont"


TEMP_GAPS = ['temp_delta', 'temp_change_48h']


def _synthetic(hours=60 * 24):
    idx = pd.date_range('2026-01-01', periods=hours, freq='h', tz='UTC')
    rng = np.random.default_rng(0)
    return pd.DataFrame({'consumption_mw': 50000 + rng.normal(0, 2000, hours),
                         'temperature_c': 8 + rng.normal(0, 3, hours)}, index=idx)


def test_temperature_gaps_by_hand():
    df = _synthetic()
    f, t = features.build(df), df['temperature_c']
    # weights halve every 12 hours, over the hours up to the target hour
    def smooth(i):
        w = 0.5 ** (np.arange(i, -1, -1) / 12)
        return (t.iloc[:i + 1] * w).sum() / w.sum()
    i = 1000
    assert f['temp_change_48h'].iloc[i] == pytest.approx(smooth(i) - smooth(i - 48))
    # reference: the 168 hours that end 48 hours before the target, the window of level_7d
    assert f['temp_delta'].iloc[i] == pytest.approx(smooth(i) - t.iloc[i - 48 - 167:i - 48 + 1].mean())


def test_no_feature_uses_what_is_unknown_at_issue_time():
    """Changing every consumption after D-1 and every temperature after D+1 changes no feature of D+1."""
    df = _synthetic()
    hours = features.target_hours('2026-02-14')
    known = features.build(df).loc[hours, features.FEATURES]
    changed = df.copy()
    issue_day = hours[0] - pd.Timedelta(hours=24)
    changed.loc[changed.index >= issue_day, 'consumption_mw'] = np.nan
    changed.loc[changed.index > hours[-1], 'temperature_c'] = 99.0
    pd.testing.assert_frame_equal(features.build(changed).loc[hours, features.FEATURES], known)


def test_temperature_gaps_do_not_use_consumption():
    df = _synthetic()
    other = df.assign(consumption_mw=1.0)
    pd.testing.assert_frame_equal(features.build(df)[TEMP_GAPS], features.build(other)[TEMP_GAPS])


def test_temperature_gaps_with_missing_temperatures():
    df = _synthetic()
    i = 1000
    # a few missing hours in the reference week: still computed, close to the complete value
    few = df.copy()
    few.iloc[i - 100:i - 90, 1] = np.nan
    assert features.build(few)['temp_delta'].iloc[i] == pytest.approx(features.build(df)['temp_delta'].iloc[i], abs=0.5)
    # more than 18 missing hours out of 168: no value rather than a wrong reference
    many = df.copy()
    many.iloc[i - 100:i - 80, 1] = np.nan
    assert np.isnan(features.build(many)['temp_delta'].iloc[i])
    # a missing target hour has no temperature_c: `predict` refuses the day (test_pipeline)
    target = df.copy()
    target.iloc[i, 1] = np.nan
    assert np.isnan(features.build(target)['temperature_c'].iloc[i])
