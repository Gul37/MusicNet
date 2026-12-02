import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.features import CLIP_LEN, SpecConfig, log_mel
from src.inference import Classifier
from src.model import ARCHS, build_model

N_MELS, N_FRAMES = log_mel(np.zeros(CLIP_LEN, np.float32), SpecConfig()).shape


class ArchTest(unittest.TestCase):
    def test_all_architectures_give_logits_and_learn(self):
        torch.manual_seed(0)
        x = torch.randn(4, 1, N_MELS, N_FRAMES)
        y = torch.tensor([0, 1, 2, 3])
        for arch in ARCHS:
            m = build_model(arch, 10)
            self.assertEqual(tuple(m(x).shape), (4, 10), arch)
            opt = torch.optim.Adam(m.parameters(), 1e-3)
            loss0 = torch.nn.functional.cross_entropy(m(x), y)
            for _ in range(5):                                       # бір батчқа бейімделе алатынын тексеру
                opt.zero_grad()
                torch.nn.functional.cross_entropy(m(x), y).backward()
                opt.step()
            self.assertLess(float(torch.nn.functional.cross_entropy(m(x), y)), float(loss0), arch)

    def test_classifier_loads_arch_from_meta(self):
        with tempfile.TemporaryDirectory() as d:
            m = build_model("crnn", 3)
            torch.save(m.state_dict(), Path(d) / "model.pt")
            meta = {"arch": "crnn", "classes": ["a", "b", "c"], "cfg": SpecConfig().to_dict(), "widths": [32, 64, 128, 128]}
            (Path(d) / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            clf = Classifier(d)
            self.assertEqual(clf.arch, "crnn")
            P = clf.predict_segments(np.random.default_rng(0).normal(0, 0.1, 2 * CLIP_LEN).astype(np.float32))
            self.assertEqual(P.shape, (2, 3))
            np.testing.assert_allclose(P.sum(1), 1.0, rtol=1e-5)


class ResumeTest(unittest.TestCase):
    def test_training_resumes_from_checkpoint(self):
        import soundfile as sf
        from src.train import train_iter
        with tempfile.TemporaryDirectory() as d:
            rng = np.random.default_rng(0)
            for ci, f0 in enumerate((220, 440, 880)):
                (Path(d) / "data" / f"c{ci}").mkdir(parents=True)
                for k in range(3):
                    t_ = np.arange(16000 * 4) / 16000
                    sf.write(Path(d) / "data" / f"c{ci}" / f"{k}.wav",
                             (0.3 * np.sin(2 * np.pi * f0 * t_) + 0.01 * rng.normal(size=t_.size)).astype(np.float32), 16000)
            out = Path(d) / "out"
            kw = dict(out_dir=str(out), epochs=2, batch_size=4, workers=1, arch="crnn", log=lambda *_: None)
            for r in train_iter(str(Path(d) / "data"), **kw):
                if r["stage"] == "epoch":
                    break                                            # «компьютер өшті» 1-эпохадан кейін
            self.assertTrue((out / "checkpoint.pt").exists())
            stages = [r["stage"] for r in train_iter(str(Path(d) / "data"), **kw)]
            self.assertIn("resumed", stages)
            self.assertEqual(stages.count("epoch"), 1)               # тек 2-эпоха қайта оқытылды
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual([h["epoch"] for h in meta["history"]], [1, 2])
            self.assertFalse((out / "checkpoint.pt").exists())


if __name__ == "__main__":
    unittest.main()
