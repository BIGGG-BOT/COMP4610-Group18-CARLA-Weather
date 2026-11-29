import unittest
from unittest.mock import Mock, patch
from rq2_preflight_v0916 import wait_for_rpc


class StartupTests(unittest.TestCase):
    @patch('rq2_preflight_v0916.time.sleep')
    def test_failed_early_connection_is_replaced(self, sleep):
        early, ready = Mock(), Mock()
        early.get_world.side_effect = RuntimeError('not ready')
        api = Mock()
        api.Client.side_effect = [early, ready]
        server = Mock()
        server.poll.return_value = None
        retry = Mock()
        self.assertIs(wait_for_rpc(api, server, 10, retry), ready)
        self.assertEqual(api.Client.call_count, 2)
        retry.assert_called_once_with('not ready')
        early.get_world.assert_called_once()
        ready.get_world.assert_called_once()

    def test_exited_owned_server_does_not_attempt_rpc(self):
        api, server = Mock(), Mock()
        server.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, 'exited'):
            wait_for_rpc(api, server, 10, Mock())
        api.Client.assert_not_called()

    @patch('rq2_preflight_v0916.time.monotonic', side_effect=[0, 2])
    def test_deadline_does_not_return_unverified_client(self, monotonic):
        api = Mock()
        with self.assertRaisesRegex(RuntimeError, 'timed out'):
            wait_for_rpc(api, Mock(), 1, Mock())
        api.Client.assert_not_called()


if __name__ == '__main__':
    unittest.main()
