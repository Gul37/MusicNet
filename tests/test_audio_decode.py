import io
import unittest

import av
import numpy as np
from unittest.mock import patch

from src.features import load_uploaded_audio


class UploadedAudioTests(unittest.TestCase):
    def test_decodes_m4a_and_trims_to_requested_duration(self):
        buffer = io.BytesIO()
        container = av.open(buffer, mode="w", format="mp4")
        stream = container.add_stream("aac", rate=44100)
        stream.layout = "stereo"
        samples = (np.sin(2 * np.pi * 440 * np.arange(44100 * 3) / 44100) * 0.2).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(np.stack([samples, samples]), format="fltp", layout="stereo")
        frame.sample_rate = 44100
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
        container.close()

        uploaded_file = io.BytesIO(buffer.getvalue())
        uploaded_file.seek(0, io.SEEK_END)
        decoded = load_uploaded_audio(uploaded_file, sr=32000, duration_sec=1.5)

        self.assertEqual(decoded.ndim, 1)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertAlmostEqual(len(decoded) / 32000, 1.5, delta=0.01)

    def test_rejects_files_without_audio(self):
        with self.assertRaises(ValueError):
            load_uploaded_audio(b"not an audio file", duration_sec=1)

    def test_falls_back_to_librosa_when_pyav_rejects_mp3(self):
        buffer = io.BytesIO()
        container = av.open(buffer, mode="w", format="mp3")
        stream = container.add_stream("libmp3lame", rate=44100)
        stream.layout = "stereo"
        samples = (np.sin(2 * np.pi * 440 * np.arange(44100 * 3) / 44100) * 0.2).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(np.stack([samples, samples]), format="fltp", layout="stereo")
        frame.sample_rate = 44100
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
        container.close()

        with patch("src.features.av.open", side_effect=av.error.InvalidDataError(22, "test fallback")):
            decoded = load_uploaded_audio(buffer.getvalue(), sr=32000, duration_sec=1.5)

        self.assertAlmostEqual(len(decoded) / 32000, 1.5, delta=0.01)
        self.assertTrue(np.isfinite(decoded).all())


if __name__ == "__main__":
    unittest.main()
