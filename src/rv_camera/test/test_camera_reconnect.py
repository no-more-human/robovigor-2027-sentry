"""Offline hot-plug tests using the real capture thread and a fake gxipy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier, Event
import time
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv_camera.galaxy_driver import GalaxyCameraDriver  # noqa: E402


def camera(value):
    cam = Mock()
    cam.BalanceRatioSelector.is_implemented.return_value = False
    cam.PixelColorFilter.is_implemented.return_value = False
    cam.PixelFormat.get.return_value = (0, "BayerRG8")
    raw = Mock()
    raw.get_status.return_value = 0
    raw.get_numpy_array.return_value = np.full((8, 8), value, np.uint8)

    def read(timeout):
        time.sleep(0.002)
        return raw

    cam.data_stream = [Mock(get_image=Mock(side_effect=read))]
    return cam


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        sdk = Mock()
        sdk.GxFrameStatusList.SUCCESS = 0
        self.manager = sdk.DeviceManager.return_value
        self.devices = {}
        self.manager.update_device_list.side_effect = lambda: (
            len(self.devices), [{"sn": sn} for sn in self.devices]
        )
        self.manager.open_device_by_sn.side_effect = self.devices.__getitem__
        mock_sdk = patch.dict(sys.modules, gxipy=sdk)
        mock_sdk.start()
        self.addCleanup(mock_sdk.stop)
        self.logger = Mock()
        self.driver = GalaxyCameraDriver(rotate_180=True, logger=self.logger)
        self.driver._FRAME_TIMEOUT = 0.07
        self.driver._RETRY_DELAY = 0.01
        self.addCleanup(self.driver.stop)

    def wait_for(self, predicate):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.003)
        self.fail("timed out waiting for " + str(predicate))

    def test_unplugged_start_and_interruptible_stop(self):
        self.driver._RETRY_DELAY = 5
        self.driver.start()
        self.wait_for(lambda: self.manager.update_device_list.called)
        self.driver.stop()
        self.assertFalse(self.driver._thread.is_alive())
        self.assertEqual(self.driver.get_frame(), (None, 0.0))

    def test_late_attach_and_failed_initialization(self):
        self.driver.start()
        self.wait_for(lambda: self.manager.update_device_list.called)
        bad = camera(1)
        bad.stream_on.side_effect = RuntimeError("busy")
        bad.stream_off.side_effect = RuntimeError("not streaming")
        self.devices["A"] = bad
        self.wait_for(lambda: bad.close_device.called)
        self.devices["B"] = camera(2)
        del self.devices["A"]
        attempts = self.manager.update_device_list.call_count
        self.wait_for(lambda: self.manager.update_device_list.call_count > attempts)
        self.devices["A"] = camera(3)
        self.wait_for(lambda: self.driver.get_frame()[0] is not None)
        self.devices["B"].stream_on.assert_not_called()
        self.assertEqual(self.driver.serial_number, "A")

    def test_disconnect_drops_frame_and_pins_serial(self):
        first = self.devices["A"] = camera(1)
        self.driver.start()
        self.wait_for(lambda: self.driver.frames_skipped > 0)
        self.devices["B"] = camera(2)
        del self.devices["A"]
        first.data_stream[0].get_image.side_effect = OSError("unplugged")
        self.wait_for(lambda: first.close_device.called)
        self.assertEqual(self.driver.get_frame(), (None, 0.0))
        self.wait_for(lambda: self.manager.update_device_list.call_count >= 2)
        self.devices["B"].stream_on.assert_not_called()
        second = self.devices["A"] = camera(3)
        self.wait_for(lambda: self.driver.reconnect_count == 1)
        frame, stamp = self.driver.get_frame()
        self.assertTrue((frame == 3).all())
        self.assertGreater(stamp, 0)
        self.wait_for(lambda: self.logger.info.call_count == 2)
        second.ExposureTime.set.assert_called_once_with(self.driver.exposure_us)
        second.Gain.set.assert_called_once_with(self.driver.gain_db)
        self.driver.stop()
        second.close_device.assert_called_once()
        self.assertEqual(self.driver.get_frame(), (None, 0.0))

    def test_transient_errors_do_not_reopen(self):
        cam = self.devices["A"] = camera(4)
        read = cam.data_stream[0].get_image
        good = read.side_effect
        errors = iter([None, RuntimeError("temporary")])

        def intermittent(timeout):
            item = next(errors, good)
            if isinstance(item, Exception):
                raise item
            return good(timeout) if item is good else None

        read.side_effect = intermittent
        self.driver.start()
        self.wait_for(lambda: self.driver.get_frame()[0] is not None)
        self.assertEqual(self.manager.open_device_by_sn.call_count, 1)

    def test_persistent_timeout_or_conversion_error(self):
        bad_raw = Mock()
        bad_raw.get_status.return_value = 0
        bad_raw.get_numpy_array.side_effect = RuntimeError("conversion failed")
        for result in (None, bad_raw):
            with self.subTest(result=result):
                cam = self.devices["A"] = camera(5)
                cam.data_stream[0].get_image.side_effect = lambda timeout: result
                self.driver.start()
                self.wait_for(lambda: cam.close_device.called)
                self.devices["A"] = camera(6)
                self.wait_for(lambda: self.driver.get_frame()[0] is not None)
                self.driver.stop()

    def test_slow_consumer_and_repeated_start(self):
        cam = self.devices["A"] = camera(7)
        self.driver.start()
        worker = self.driver._thread
        self.driver.start()
        self.assertIs(worker, self.driver._thread)
        self.wait_for(lambda: self.driver.frames_skipped > 0)
        self.logger.info.assert_called_once()
        deadline = time.monotonic() + self.driver._FRAME_TIMEOUT
        self.wait_for(lambda: time.monotonic() >= deadline)
        skipped = self.driver.frames_skipped
        self.wait_for(lambda: self.driver.frames_skipped >= skipped + 2)
        self.assertEqual(self.driver.state, "streaming")
        cam.close_device.assert_not_called()
        self.driver.stop()
        self.driver.stop()
        cam.close_device.assert_called_once()
        self.assertEqual(self.driver.state, "stopped")

    def test_twenty_reconnects(self):
        self.driver._FRAME_TIMEOUT = 0.025
        self.devices["A"] = camera(0)
        self.driver.start()
        self.wait_for(lambda: self.driver.state == "streaming")
        for cycle in range(1, 21):
            old = self.devices["A"]
            self.devices["A"] = camera(cycle)
            old.data_stream[0].get_image.side_effect = OSError("unplugged")
            self.wait_for(lambda: self.driver.reconnect_count == cycle)
            old.close_device.assert_called_once()
            frame, _ = self.driver.get_frame()
            self.assertTrue((frame == cycle).all())
        self.assertEqual(self.manager.open_device_by_sn.call_count, 21)

    def test_restart_after_stop_timeout(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def blocked_read(timeout):
            entered.set()
            release.wait(8)

        first = self.devices["A"] = camera(1)
        first.data_stream[0].get_image.side_effect = blocked_read
        self.driver.start()
        worker = self.driver._thread
        self.assertTrue(entered.wait(2))
        self.logger.info.assert_not_called()
        self.driver.stop()
        self.assertTrue(worker.is_alive())
        with self.assertRaises(RuntimeError):
            self.driver.start()
        self.assertIs(self.driver._thread, worker)
        self.assertTrue(self.driver._stop.is_set())
        release.set()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        first.close_device.assert_called_once()
        self.devices["A"] = camera(2)
        self.driver.start()
        self.wait_for(lambda: self.driver.get_frame()[0] is not None)

    def test_offline_and_runtime_settings_survive_reconnect(self):
        first = self.devices["A"] = camera(1)
        first.BalanceRatioSelector.is_implemented.return_value = True
        self.driver.set_exposure(1600)
        self.driver.set_gain(7)
        self.driver.set_white_balance(1.2, 1.1, 1.4)
        self.driver.start()
        self.wait_for(lambda: self.driver.state == "streaming")
        first.ExposureTime.set.assert_called_once_with(1600)
        first.Gain.set.assert_called_once_with(7)
        self.assertEqual(first.BalanceRatio.set.call_args_list, [call(1.2), call(1.1), call(1.4)])

        self.driver.set_exposure(1800)
        self.driver.set_gain(8)
        self.driver.set_white_balance(1.5, 1.0, 1.6)
        first.ExposureTime.set.assert_called_with(1800)
        first.Gain.set.assert_called_with(8)
        first.BalanceRatio.set.assert_has_calls([call(1.5), call(1.0), call(1.6)])
        second = self.devices["A"] = camera(2)
        second.BalanceRatioSelector.is_implemented.return_value = True
        first.data_stream[0].get_image.side_effect = OSError("unplugged")
        self.wait_for(lambda: self.driver.reconnect_count == 1)
        second.ExposureTime.set.assert_called_once_with(1800)
        second.Gain.set.assert_called_once_with(8)
        self.assertEqual(second.BalanceRatio.set.call_args_list, [call(1.5), call(1.0), call(1.6)])

    def test_failed_write_does_not_replace_reconnect_settings(self):
        cam = self.devices["A"] = camera(1)
        cam.BalanceRatioSelector.is_implemented.return_value = True
        self.driver.start()
        self.wait_for(lambda: self.driver.state == "streaming")
        previous = self.driver.exposure_us, self.driver.gain_db, self.driver.wb_rgb
        for feature, setter, args in (
            (cam.ExposureTime, self.driver.set_exposure, (1700,)),
            (cam.Gain, self.driver.set_gain, (6,)),
            (cam.BalanceRatio, self.driver.set_white_balance, (1.5, 1.1, 1.3)),
        ):
            feature.set.side_effect = RuntimeError("rejected")
            with self.assertRaises(RuntimeError):
                setter(*args)
        self.assertEqual((self.driver.exposure_us, self.driver.gain_db, self.driver.wb_rgb), previous)

    def test_stop_cancels_pending_open(self):
        for stage in ("enumerate", "open", "configure", "exposure"):
            with self.subTest(stage=stage):
                cam = self.devices["A"] = camera(1)
                entered, release = Event(), Event()

                def pause(result):
                    def blocked(*args):
                        entered.set()
                        release.wait(5)
                        return result
                    return blocked

                devices = (1, [{"sn": "A"}])
                self.manager.update_device_list.side_effect = pause(devices) if stage == "enumerate" else None
                self.manager.update_device_list.return_value = devices
                self.manager.open_device_by_sn.side_effect = pause(cam) if stage == "open" else None
                self.manager.open_device_by_sn.return_value = cam
                self.manager.reset_mock()
                if stage == "configure":
                    cam.Width.set.side_effect = pause(None)
                if stage == "exposure":
                    cam.ExposureTime.set.side_effect = pause(None)
                self.driver.start()
                worker = self.driver._thread
                try:
                    self.assertTrue(entered.wait(2))
                    # Simulate a timed-out join without waiting two seconds per stage.
                    with patch.object(worker, "join"):
                        self.driver.stop()
                finally:
                    release.set()
                    worker.join(2)
                self.assertFalse(worker.is_alive())
                cam.stream_on.assert_not_called()
                if stage == "enumerate":
                    self.manager.open_device_by_sn.assert_not_called()
                else:
                    cam.close_device.assert_called_once()
                if stage == "open":
                    cam.Width.set.assert_not_called()
                if stage == "configure":
                    cam.Height.set.assert_not_called()
                    cam.ExposureTime.set.assert_not_called()
                if stage == "exposure":
                    cam.Gain.set.assert_not_called()

    def test_partial_white_balance_write_survives_reconnect(self):
        first = self.devices["A"] = camera(1)
        first.BalanceRatioSelector.is_implemented.return_value = True
        self.driver.start()
        self.wait_for(lambda: self.driver.state == "streaming")
        old_blue = self.driver.wb_rgb[2]
        first.BalanceRatio.set.side_effect = [None, None, RuntimeError("blue rejected")]
        with self.assertRaisesRegex(RuntimeError, "blue rejected"):
            self.driver.set_white_balance(1.8, 1.2, 1.6)
        self.assertEqual(self.driver.wb_rgb, (1.8, 1.2, old_blue))
        second = self.devices["A"] = camera(2)
        second.BalanceRatioSelector.is_implemented.return_value = True
        first.data_stream[0].get_image.side_effect = OSError("unplugged")
        self.wait_for(lambda: self.driver.reconnect_count == 1)
        self.assertEqual(second.BalanceRatio.set.call_args_list, [call(1.8), call(1.2), call(old_blue)])

    def test_sync_reopen_and_ambiguous_serial(self):
        self.devices.update(A=camera(1), B=camera(2))
        with self.assertRaisesRegex(RuntimeError, "serial_number"):
            self.driver.open()
        self.manager.open_device_by_sn.assert_not_called()
        self.driver.serial_number = "B"
        for _ in range(2):
            self.assertTrue(self.driver.open())
            self.driver.stop()
        self.assertEqual(self.devices["B"].close_device.call_count, 2)
        self.devices["A"].stream_on.assert_not_called()

    def test_stop_during_white_balance(self):
        cam = self.devices["A"] = camera(1)
        cam.BalanceRatioSelector.is_implemented.return_value = True
        cam.BalanceRatio.set.side_effect = lambda value: self.driver._stop.set()
        self.driver.start()
        self.driver._thread.join(2)
        cam.BalanceRatio.set.assert_called_once()
        cam.stream_on.assert_not_called()
        cam.close_device.assert_called_once()

    def test_concurrent_start_has_one_worker(self):
        gate = Barrier(3)
        started = Event()
        workers = []

        def run():
            workers.append(True)
            started.set()
            self.driver._stop.wait(3)

        def start():
            gate.wait(timeout=2)
            self.driver.start()

        with patch.object(self.driver, "_capture_loop", run):
            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [pool.submit(start) for _ in range(2)]
                gate.wait(timeout=2)
                for future in calls:
                    future.result(timeout=2)
            self.assertTrue(started.wait(2))
            self.driver.stop()
        self.assertEqual(len(workers), 1)

    def test_capture_gaps_include_skips_and_recovery(self):
        self.devices["A"] = camera(1)
        self.assertTrue(self.driver.open())
        with patch("rv_camera.galaxy_driver.time.perf_counter") as clock:
            for tick in range(51):
                clock.return_value = 10.0 + tick * 0.01
                self.assertTrue(self.driver._capture_one())
            frame, _, gap = self.driver.get_frame_with_gap()
            self.assertIsNotNone(frame)
            self.assertEqual(gap, 0.0)  # 缓存的首帧早于后续跳帧
            clock.return_value = 10.51
            self.assertTrue(self.driver._capture_one())
            self.assertAlmostEqual(self.driver.get_frame_with_gap()[2], 0.01)
            clock.return_value = 11.01
            self.assertAlmostEqual(self.driver.get_frame_with_gap()[2], 0.5)
            self.assertTrue(self.driver._capture_one())
            clock.return_value = 11.02
            self.assertTrue(self.driver._capture_one())
            self.assertAlmostEqual(self.driver.get_frame_with_gap()[2], 0.5)
            self.assertAlmostEqual(self.driver.get_frame_with_gap()[2], 0.01)

    def test_stop_during_sync_open(self):
        entered, release = Event(), Event()
        cam = self.devices["A"] = camera(1)

        def blocked(value):
            entered.set()
            release.wait(5)

        cam.Width.set.side_effect = blocked
        cam.BalanceRatioSelector.is_implemented.return_value = True
        with ThreadPoolExecutor(max_workers=2) as pool:
            opening = pool.submit(self.driver.open)
            try:
                self.assertTrue(entered.wait(2))
                stopping = pool.submit(self.driver.stop)
                self.assertTrue(self.driver._stop.wait(1))
                stopping.result(timeout=2)
                self.driver.set_white_balance(1.8, 1.2, 1.6)
                cam.BalanceRatio.set.assert_not_called()
                with self.assertRaises(RuntimeError):
                    self.driver.start()
            finally:
                release.set()
            stopping.result(timeout=2)
            self.assertFalse(opening.result(timeout=2))
        cam.stream_on.assert_not_called()
        cam.close_device.assert_called_once()
        self.assertTrue(self.driver.open())
        self.assertEqual(cam.BalanceRatio.set.call_args_list, [call(1.8), call(1.2), call(1.6)])

    def test_gap_belongs_to_recovered_frame(self):
        self.devices["A"] = camera(1)
        self.assertTrue(self.driver.open())
        with patch("rv_camera.galaxy_driver.time.perf_counter") as clock:
            clock.return_value = 10.0
            self.driver._capture_one()
            clock.return_value = 10.3
            self.driver._capture_one()
            _, stamp, gap = self.driver.get_frame_with_gap()
            self.assertEqual(stamp, 10.0)
            self.assertLess(gap, 0.2)
            clock.return_value = 10.31
            self.driver._capture_one()
            _, stamp, gap = self.driver.get_frame_with_gap()
            self.assertEqual(stamp, 10.31)
            self.assertAlmostEqual(gap, 0.3)
