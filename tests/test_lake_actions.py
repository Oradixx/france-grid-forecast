"""The two actions that load and save the `data` branch, run for real against a local git remote.
The forecast log on that branch cannot be downloaded again: no failure may ever replace it."""
import os
import subprocess

import pandas as pd
import pytest
import yaml

from conftest import ROOT
from gridforecast import forecast

URL = 'https://x-access-token:${{ github.token }}@github.com/${{ github.repository }}.git'
LOG = 'forecasts/forecasts.parquet'


def git(*args, cwd):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


class Runner:
    """A GitHub runner reduced to what the actions use: a workspace, bash -e and a remote."""

    def __init__(self, tmp):
        self.remote, self.work, self.bin = tmp / 'remote.git', tmp / 'work', tmp / 'bin'
        self.work.mkdir()
        self.bin.mkdir()
        self.lake = self.work / 'lake'
        git('init', '--quiet', '--bare', '-b', 'main', str(self.remote), cwd=tmp)
        git('init', '--quiet', '-b', 'main', cwd=self.work)  # the workspace is a checkout of the code
        self.stub('sleep', 'exit 0')
        self.stub('du', 'exit 0')  # GNU options, missing on macOS

    def stub(self, name, script):
        (self.bin / name).write_text(f'#!/bin/bash\n{script}\n')
        (self.bin / name).chmod(0o755)

    def break_git(self, command, code=128):
        """Make one git command fail, as it does when the network drops."""
        real = subprocess.run(['which', 'git'], capture_output=True, text=True, check=True).stdout.strip()
        self.stub('git', f'if [ "$1" = "{command}" ]; then exit {code}; fi\nexec {real} "$@"')

    def repair_git(self):
        (self.bin / 'git').unlink()

    def action(self, name):
        step = yaml.safe_load((ROOT / '.github/actions' / name / 'action.yml').read_text())['runs']['steps'][0]
        script = step['run'].replace(URL, self.remote.as_uri())  # a plain path would ignore --depth
        script = script.replace('${{ github.run_id }}', '1')
        assert '${{' not in script
        cwd = self.work / step.get('working-directory', '.')
        if not cwd.exists():
            return 1  # the runner refuses to start the step
        env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}'}
        return subprocess.run(['bash', '--noprofile', '--norc', '-eo', 'pipefail', '-c', script], cwd=cwd, env=env).returncode

    def write(self, text):
        (self.lake / LOG).parent.mkdir(parents=True, exist_ok=True)
        (self.lake / LOG).write_text(text)

    def publish(self, text):
        """Another writer replaces the data branch."""
        other = self.work.parent / f'other-{text}'
        other.mkdir()
        git('init', '--quiet', '-b', 'data', cwd=other)
        (other / 'forecasts').mkdir()
        (other / LOG).write_text(text)
        git('add', '-A', cwd=other)
        git('commit', '--quiet', '-m', text, cwd=other)
        git('push', '--quiet', '--force', str(self.remote), 'data', cwd=other)

    def published(self):
        return git('show', f'data:{LOG}', cwd=self.remote)


@pytest.fixture
def runner(tmp_path):
    return Runner(tmp_path)


def test_first_run_creates_the_branch(runner):
    assert runner.action('checkout-lake') == 0
    runner.write('day 1')
    assert runner.action('save-lake') == 0
    assert runner.published() == 'day 1'


def test_a_normal_run_replaces_the_snapshot_it_started_from(runner):
    runner.publish('day 1')
    assert runner.action('checkout-lake') == 0
    assert (runner.lake / LOG).read_text() == 'day 1'
    assert git('rev-parse', '--is-shallow-repository', cwd=runner.lake) == 'true'
    runner.write('day 1, day 2')
    assert runner.action('save-lake') == 0
    assert runner.published() == 'day 1, day 2'
    assert git('rev-list', '--count', 'data', cwd=runner.remote) == '1'


@pytest.mark.parametrize('command', ['ls-remote', 'clone'])
def test_a_network_failure_is_not_a_first_run(runner, command):
    runner.publish('history')
    runner.break_git(command)
    assert runner.action('checkout-lake') != 0
    runner.repair_git()
    if runner.lake.exists():  # the save step runs even after a failure
        runner.write('only today')
    assert runner.action('save-lake') != 0
    assert runner.published() == 'history'


def test_a_half_finished_checkout_is_never_saved(runner):
    runner.publish('history')
    git('clone', '--quiet', '--branch', 'data', str(runner.remote), 'lake', cwd=runner.work)
    (runner.lake / LOG).unlink()
    (runner.lake / 'current.json').write_text('{}')  # some files made it, the log did not
    assert runner.action('save-lake') != 0
    assert runner.published() == 'history'


def test_an_unfinished_first_checkout_is_never_saved(runner):
    """Without a data branch, nothing on the remote would refuse the push: only the missing marker does."""
    git('init', '--quiet', '-b', 'data', 'lake', cwd=runner.work)
    git('remote', 'add', 'origin', runner.remote.as_uri(), cwd=runner.lake)
    runner.write('partial')
    assert runner.action('save-lake') != 0
    assert git('branch', '--list', 'data', cwd=runner.remote) == ''


def test_a_lake_without_its_own_repository_is_never_saved(runner):
    runner.publish('history')
    git('remote', 'add', 'origin', str(runner.remote), cwd=runner.work)
    runner.write('only today')  # git would use the repository of the code, one level up
    assert runner.action('save-lake') != 0
    assert runner.published() == 'history'


@pytest.mark.parametrize('before', [None, 'history'])
def test_a_snapshot_written_since_the_checkout_is_kept(runner, before):
    if before:
        runner.publish(before)
    assert runner.action('checkout-lake') == 0
    runner.publish('newer')
    runner.write('older')
    assert runner.action('save-lake') != 0
    assert runner.published() == 'newer'


@pytest.mark.parametrize('write', ['append', 'evaluate'])
def test_an_interrupted_write_leaves_the_log_as_it_was(tmp_path, monkeypatch, write):
    """A cancelled run still saves its lake: a truncated log would replace the good one."""
    path = tmp_path / 'forecasts.parquet'
    hour = pd.Timestamp('2026-06-27 00:00', tz='UTC')
    day = pd.DataFrame({'issue_date': ['2026-06-26'], 'target_hour_utc': [hour], 'forecast_mw': [1.0]})
    forecast.append(day, path)
    good = path.read_bytes()

    def interrupted(self, target, **kwargs):
        target.write_bytes(b'PAR1')
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, 'to_parquet', interrupted)
    with pytest.raises(KeyboardInterrupt):
        if write == 'append':
            forecast.append(day.assign(issue_date='2026-06-27'), path)
        else:
            forecast.evaluate(pd.DataFrame({'consumption_mw': [1.0], 'rte_forecast_d1_mw': [1.0]}, index=[hour]), path)
    assert path.read_bytes() == good
