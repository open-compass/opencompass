import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from opencompass.runners.rjob import RJOBRunner

TERMINAL_SUCCEEDED = (
    '12-03 14:29:43 [INFO] rjob oc-infer-11516-08d51719 (showname=): '
    'Succeeded\n'
    '12-03 14:29:43 [INFO]   |- task t0: 1 replicas '
    "{'active': 0, 'succeeded': 1, 'failed': 0, 'created_failed': 0, "
    "'pending': 0, 'stopped': 0}\n"
    '12-03 14:29:43 [INFO]        |- replica '
    'oc-infer-11516-08d51719-rqcbc: SUCCEED, '
    'gpu-lg-cmc-h-h200-0248.host.h.pjlab.org.cn\n')

TERMINAL_FAILED = (
    '12-03 14:29:43 [INFO] rjob oc-infer-11516-08d51719 (showname=): '
    'Failed\n'
    '12-03 14:29:43 [INFO]   |- task t0: 1 replicas '
    "{'active': 0, 'succeeded': 0, 'failed': 1, 'created_failed': 0, "
    "'pending': 0, 'stopped': 0}\n")


def running_output(job='oc-infer-11516-08d51719'):
    return (f'12-03 14:24:38 [INFO] rjob {job} (showname=): Running\n'
            '12-03 14:24:38 [INFO]   |- task t0: 1 replicas '
            "{'active': 1, 'succeeded': 0, 'failed': 0, 'created_failed': 0, "
            "'pending': 0, 'stopped': 0}\n")


class _Clock:
    """Fake clock so polling does not actually sleep."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _result(stdout='', stderr='', returncode=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


class TestRunTaskStatusQuery(unittest.TestCase):
    """`_run_task` must tolerate a transient empty `rjob get` right after
    submission instead of silently returning ``None``."""

    def setUp(self):
        self.clock = _Clock()
        self._log_fd, self.log_path = tempfile.mkstemp(suffix='.out')
        os.close(self._log_fd)
        self.patches = [
            mock.patch('opencompass.runners.rjob.time.sleep',
                       self.clock.sleep),
            mock.patch('opencompass.runners.rjob.time.monotonic',
                       self.clock.monotonic),
        ]
        for patch in self.patches:
            patch.start()
        self.runner = RJOBRunner(
            task={'type': 'OpenICLInfer'},
            rjob_cfg={
                'status_query_timeout': 60,
                'status_query_interval': 10,
            },
        )

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        os.unlink(self.log_path)

    def _run(self, side_effect=None, return_value=None, job='oc-infer-1-abcd'):
        with mock.patch('opencompass.runners.rjob.subprocess.run',
                        side_effect=side_effect,
                        return_value=return_value) as run_mock:
            status = self.runner._run_task(job, self.log_path)
        return status, run_mock

    def _log_content(self):
        with open(self.log_path, encoding='utf-8') as f:
            return f.read()

    def test_empty_first_query_is_retried_until_succeeded(self):
        status, run_mock = self._run(side_effect=[
            _result(stdout=''),
            _result(stdout=running_output()),
            _result(stdout=TERMINAL_SUCCEEDED),
        ])
        self.assertEqual(status, 'FINISHED')
        self.assertEqual(run_mock.call_count, 3)

    def test_failed_query_command_is_retried(self):
        status, run_mock = self._run(side_effect=[
            _result(stdout='', stderr='connection reset', returncode=1),
            _result(stdout=running_output()),
            _result(stdout=TERMINAL_SUCCEEDED),
        ])
        self.assertEqual(status, 'FINISHED')
        self.assertEqual(run_mock.call_count, 3)

    def test_terminal_failure_returns_immediately(self):
        status, run_mock = self._run(side_effect=[
            _result(stdout=TERMINAL_FAILED),
        ])
        self.assertEqual(status, 'FAILED')
        self.assertEqual(run_mock.call_count, 1)

    def test_persistent_empty_output_raises_query_timeout(self):
        status, run_mock = self._run(
            return_value=_result(stdout='', returncode=0))
        self.assertEqual(status, 'QUERY_TIMEOUT')
        self.assertGreater(run_mock.call_count, 1)
        # bounded: never spins forever, and the budget is respected
        self.assertLessEqual(run_mock.call_count, 10)
        self.assertGreaterEqual(sum(self.clock.sleeps), 60)

    def test_timeout_report_keeps_first_miss_details_and_redacts_secret(self):
        status, _ = self._run(side_effect=[
            _result(stdout='', stderr='', returncode=0),
        ] + [
            _result(stdout='',
                    stderr='auth failed token=abcd1234secret',
                    returncode=2)
        ] * 20)
        self.assertEqual(status, 'QUERY_TIMEOUT')
        log_content = self._log_content()
        self.assertIn('RJob 状态查询超时', log_content)
        self.assertIn('first', log_content.lower())
        # exit code of the missed query is preserved
        self.assertIn('returncode=0', log_content)
        # secrets are redacted before being reported
        self.assertNotIn('abcd1234secret', log_content)
        self.assertIn('<redacted>', log_content)

    def test_miss_budget_resets_after_a_parsable_status(self):
        # 5 misses (50s) + a parsable status + 5 misses (50s) + success:
        # the consecutive-miss budget is 60s, so this must not time out.
        status, _ = self._run(side_effect=[
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=running_output()),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=''),
            _result(stdout=TERMINAL_SUCCEEDED),
        ])
        self.assertEqual(status, 'FINISHED')

    def test_queued_status_keeps_waiting(self):
        queued = ('12-03 16:20:00 [INFO] rjob oc-infer-1-abcd '
                  '(showname=): InQueue\n')
        status, run_mock = self._run(side_effect=[
            _result(stdout=queued),
            _result(stdout=running_output()),
            _result(stdout=TERMINAL_SUCCEEDED),
        ])
        self.assertEqual(status, 'FINISHED')
        self.assertEqual(run_mock.call_count, 3)


if __name__ == '__main__':
    unittest.main()
