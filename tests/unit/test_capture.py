"""The way from the audio callback to the disk: nothing is lost, and whatever the device loses is written down."""

import struct
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from eardaw.live.capture import Recorder, Ring, Spool
from eardaw.project import read_float_wav, write_float_wav

SR = 48000
FINE = SimpleNamespace(input_overflow=False)
LOST = SimpleNamespace(input_overflow=True)


def ramp(n, channels=2, first=0):
    """Every sample has its own value, so any loss, repeat or swap shows."""
    return (np.arange(first, first + n, dtype=np.float32)[:, None] + 0.25 * np.arange(channels, dtype=np.float32)) / 2**20


def at(seconds):
    return SimpleNamespace(inputBufferAdcTime=seconds)


@pytest.fixture
def spool(tmp_path):
    with Spool(tmp_path / "original.wav", SR, 2) as s:
        yield s


class TestRing:
    def test_gives_back_what_went_in_across_its_own_end(self):
        ring, out, x = Ring(2, 100), [], ramp(1000)
        for i in range(0, 1000, 80):
            assert ring.write(x[i : i + 80]) == len(x[i : i + 80])
            out += [ring.read(33), ring.read(99)]
        assert np.array_equal(np.concatenate(out), x)

    def test_when_full_it_keeps_the_old_and_says_how_much_fit(self):
        ring, x = Ring(2, 100), ramp(150)
        assert ring.write(x[:80]) == 80
        assert ring.write(x[80:]) == 20
        assert np.array_equal(ring.read(1000), x[:100])

    def test_one_thread_may_write_while_another_reads(self):
        ring, x, out = Ring(1, 1024), ramp(200_000, 1), []

        def write():
            i = 0
            while i < len(x):
                i += ring.write(x[i : i + 480])

        t = threading.Thread(target=write)
        t.start()
        while sum(map(len, out)) < len(x):
            out.append(ring.read(700))
        t.join()
        assert np.array_equal(np.concatenate(out), x)


class TestSpool:
    def test_makes_the_same_file_as_writing_it_in_one_go(self, tmp_path, spool):
        x = ramp(10_000).T
        for i in range(0, 10_000, 777):
            spool.append(x[:, i : i + 777])
        spool.flush()
        write_float_wav(tmp_path / "whole.wav", x, SR)
        assert spool.path.read_bytes() == (tmp_path / "whole.wav").read_bytes()

    def test_the_file_is_valid_after_every_flush(self, spool):
        x = ramp(3000).T
        for i in range(3):
            spool.append(x[:, i * 1000 : (i + 1) * 1000])
            spool.flush()
            got, sr = read_float_wav(spool.path)
            assert sr == SR and np.array_equal(got, x[:, : (i + 1) * 1000])

    def test_reads_any_part_while_still_growing(self, spool):
        x = ramp(5000).T
        spool.append(x)
        assert np.array_equal(spool.read(1234, 4321), x[:, 1234:4321])
        assert spool.read(4000, 9999).shape == (2, 1000)

    def test_saving_while_recording_never_touches_the_sound(self, spool):
        """One thread brings audio to the disk while others update the header and read. No sample may land anywhere else."""
        x, step, over, wrong = ramp(40_000).T, 16, threading.Event(), []

        def save():
            while not over.is_set():
                spool.flush()

        def look():
            while not over.is_set():
                try:
                    n = spool.frames
                    if not np.array_equal(spool.read(max(0, n - 500), n), x[:, max(0, n - 500) : n]):
                        wrong.append(n)
                except Exception as e:
                    wrong.append(e)

        others = [threading.Thread(target=f) for f in (save, look)]
        before = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            for t in others:
                t.start()
            for i in range(0, x.shape[1], step):
                spool.append(x[:, i : i + step])
        finally:
            over.set()
            sys.setswitchinterval(before)
        for t in others:
            t.join()
        assert not wrong
        assert np.array_equal(spool.read(0, x.shape[1]), x)

    def test_refuses_to_outgrow_the_wav_format(self, spool, monkeypatch):
        monkeypatch.setattr("eardaw.live.capture.LARGEST", 8 * 1000)
        with pytest.raises(OSError, match="4 GB"):
            spool.append(ramp(1001).T)

    def test_header_counts_match(self, spool):
        spool.append(ramp(100).T)
        spool.flush()
        raw = spool.path.read_bytes()
        assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8


class TestRecorder:
    def feed(self, recorder, x, block=480, status=FINE, start=0.0):
        for i in range(0, len(x), block):
            recorder.callback(x[i : i + block], len(x[i : i + block]), at(start + i / SR), status)

    def test_everything_reaches_the_disk_untouched(self, spool):
        r, x = Recorder(spool), ramp(SR)
        for i in range(0, SR, 4800):
            self.feed(r, x[i : i + 4800], start=i / SR)
            r.drain()
        assert np.array_equal(spool.read(0, SR), x.T)
        assert r.gaps == []

    def test_the_callback_copies_because_the_device_reuses_its_buffer(self, spool):
        r, block = Recorder(spool), ramp(480)
        want = block.copy()
        r.callback(block, 480, at(0), FINE)
        block[:] = 9
        r.drain()
        assert np.array_equal(spool.read(0, 480), want.T)

    def test_a_full_buffer_is_logged_with_the_exact_place_and_length(self, spool):
        r, x = Recorder(spool, ring_sec=0.05), ramp(SR // 2)  # holds 2400 frames
        self.feed(r, x[:4800])
        r.drain()
        self.feed(r, x[4800:6000], start=0.1)
        r.drain()
        (gap,) = r.gaps
        assert (gap.start_sample, gap.frames, gap.cause, gap.exact) == (2400, 2400, "buffer_full", True)
        got = spool.read(0, 6000)
        assert np.array_equal(got[:, :2400], x[:2400].T)
        assert not got[:, 2400:4800].any()  # silence keeps every later sound at its real time
        assert np.array_equal(got[:, 4800:], x[4800:6000].T)

    def test_samples_the_device_lost_are_measured_with_its_own_clock(self, spool):
        r, x = Recorder(spool), ramp(4800)
        self.feed(r, x[:2400])
        r.callback(x[4320:4800], 480, at(4320 / SR), LOST)
        r.drain()
        (gap,) = r.gaps
        assert (gap.start_sample, gap.frames, gap.cause, gap.exact) == (2400, 1920, "device", True)
        assert np.array_equal(spool.read(4320, 4800), x[4320:4800].T)

    @pytest.mark.parametrize("clock", [0.0, 2400 / SR, 9e9, float("nan")])
    def test_a_device_without_a_useful_clock_still_gets_its_loss_reported(self, spool, clock):
        r, x = Recorder(spool), ramp(2880)
        self.feed(r, x[:2400])
        r.callback(x[2400:], 480, at(clock), LOST)
        r.drain()
        (gap,) = r.gaps
        assert (gap.start_sample, gap.frames, gap.cause, gap.exact) == (2400, 0, "device", False)
        assert np.array_equal(spool.read(0, 2880), x.T)

    def test_an_overflow_before_the_first_block_loses_nothing_we_could_place(self, spool):
        r = Recorder(spool)
        r.callback(ramp(480), 480, at(5.0), LOST)
        r.drain()
        assert spool.frames == 480 and [g.start_sample for g in r.gaps] == [0]

    def test_stops_exactly_at_the_time_limit(self, spool):
        r, x = Recorder(spool, limit_sec=0.1), ramp(9600)
        self.feed(r, x)
        r.drain()
        assert spool.frames == 4800 and r.limit_reached.is_set() and r.gaps == []

    def test_a_disk_that_fails_ends_the_recording_and_keeps_what_was_written(self, spool, monkeypatch):
        r, x = Recorder(spool), ramp(4800)
        self.feed(r, x[:2400])
        r.drain()

        def full(_):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(spool, "append", full)
        self.feed(r, x[2400:], start=0.05)
        r.drain()
        assert "No space left" in str(r.failed) and spool.frames == 2400
        assert [(g.start_sample, g.frames, g.cause) for g in r.gaps] == [(2400, 2400, "disk")]

    def test_the_background_thread_empties_the_buffer_and_tells(self, spool):
        seen = threading.Event()
        r, x = Recorder(spool, on_audio=lambda frames: seen.set() if frames == 4800 else None), ramp(4800)
        r.start()
        self.feed(r, x)
        assert seen.wait(3)
        r.stop()
        assert np.array_equal(read_float_wav(spool.path)[0], x.T)
