"""Мәтінмен музыка іздеу және тректі сөзбен сипаттау: CLAP (Contrastive Language-Audio Pretraining).

CLAP (Wu et al., 2023, LAION) екі кодерден тұрады: дыбыс кодері (HTSAT, спектрограмма-трансформер) және мәтін
кодері (RoBERTa). Олар ≈ 630 мың «дыбыс — сипаттама» жұбында contrastive тәсілмен бірге оқытылған: сәйкес
жұптың векторлары жақындатылады, бөтен жұптардыкі алыстатылады. Нәтижесінде дыбыс пен мәтін бір 512 өлшемді
кеңістікке түседі, ал олардың косинус ұқсастығы «бұл сипаттама осы дыбысқа қаншалықты сай» дегенді білдіреді.

Қолданылуы (оқытусыз, zero-shot):
  1) іздеу — кітапхананың әр әні бір рет векторға айналады (data/clap_index.npz); сұраныс мәтіні векторға
     айналып, ең жақын әндер қайтарылады;
  2) сипаттама — жүктелген трек сөздік тізіміндегі сипаттамалармен салыстырылады (көңіл-күй, вокал, аспап).
Модель ағылшынша сипаттамаларда оқытылған, сондықтан сайттағы дайын сұраныстар ағылшынша промптқа аударылған.
Ескерту: laion/larger_clap_music-тің HF нұсқасы бұзық (logit_scale ≈ 0,03, барлық мәтінге бірдей вектор) —
сондықтан жалпы laion/clap-htsat-unfused қолданылады.

    python -m src.clap_search build      → data/clap_index.npz (кітапхананың барлық әндері)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

MODEL_NAME = "laion/clap-htsat-unfused"
SR = 48000
WIN_SEC = 10.0
N_WIN = 3
INDEX = Path("data/clap_index.npz")
LIBRARY = Path("data/library")
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}

# Дайын сұраныстар: (kk, ru, en) атауы → ағылшынша промпт
PRESETS = [
    (("Мұңды баяу ән", "Грустная медленная песня", "Sad slow song"), "a sad slow melancholic song"),
    (("Көңілді би әуені", "Весёлая танцевальная", "Happy dance music"), "happy upbeat dance music with a strong beat"),
    (("Тыныш, жайлы", "Спокойная", "Calm and relaxing"), "calm relaxing soft music"),
    (("Фортепиано", "Фортепиано", "Piano"), "solo piano music"),
    (("Акустикалық гитара", "Акустическая гитара", "Acoustic guitar"), "a song with acoustic guitar"),
    (("Рок", "Рок", "Rock"), "rock music with loud electric guitars and drums"),
    (("Рэп", "Рэп", "Rap"), "rap song with a hip hop beat"),
    (("Электронды", "Электронная", "Electronic"), "electronic music with synthesizers"),
    (("Оркестр", "Оркестр", "Orchestra"), "orchestral music with strings"),
    (("Халық әуені, ішекті аспап", "Народная, щипковые", "Folk, plucked strings"),
     "traditional folk music played on a plucked string instrument"),
    (("Әйел дауысы", "Женский вокал", "Female vocals"), "a song sung by a female singer"),
    (("Ер дауысы", "Мужской вокал", "Male vocals"), "a song sung by a male singer"),
]

# Тректі сипаттау: әр топтан бір сипаттама таңдалады
TAG_GROUPS = {
    ("Көңіл-күй", "Настроение", "Mood"): [
        (("көңілді", "весёлое", "happy"), "happy cheerful music"),
        (("мұңды", "грустное", "sad"), "sad melancholic music"),
        (("тыныш", "спокойное", "calm"), "calm relaxing music"),
        (("қуатты", "энергичное", "energetic"), "energetic intense music"),
        (("романтикалық", "романтичное", "romantic"), "romantic love song"),
        (("қараңғы", "мрачное", "dark"), "dark ominous music")],
    ("Вокал", "Вокал", "Vocals"): [
        (("ер дауысы", "мужской", "male"), "male vocals singing"),
        (("әйел дауысы", "женский", "female"), "female vocals singing"),
        (("рэп", "рэп", "rap"), "rap vocals"),
        (("вокалсыз", "без вокала", "instrumental"), "instrumental music without vocals")],
    ("Негізгі дыбыс", "Основное звучание", "Main sound"): [
        (("фортепиано", "фортепиано", "piano"), "piano"),
        (("акустикалық гитара", "акуст. гитара", "acoustic guitar"), "acoustic guitar"),
        (("электрогитара", "электрогитара", "electric guitar"), "distorted electric guitar"),
        (("синтезатор", "синтезатор", "synthesizer"), "electronic synthesizer"),
        (("ішекті аспаптар", "струнные", "strings"), "orchestral strings"),
        (("ішекті халық аспабы", "народные щипковые", "folk plucked strings"),
         "traditional plucked string instrument"),
        (("барабан мен бас", "ударные и бас", "drums and bass"), "heavy drums and bass")],
}


class Clap:
    def __init__(self, name: str = MODEL_NAME):
        from transformers import ClapModel, ClapProcessor
        self.model = ClapModel.from_pretrained(name).eval()
        self.proc = ClapProcessor.from_pretrained(name)
        self.scale = float(self.model.logit_scale_a.detach().exp())

    @torch.no_grad()
    def text(self, texts: list[str]) -> np.ndarray:
        e = self.model.get_text_features(**self.proc(text=texts, return_tensors="pt", padding=True))
        return torch.nn.functional.normalize(e, dim=-1).numpy()

    @torch.no_grad()
    def audio(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Тректің бірнеше 10 с терезесінің (басы мен соңы алынбайды) орташа, нормаланған векторы."""
        import librosa
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        W = int(WIN_SEC * SR)
        if len(y) <= W:
            wins = [y]
        else:
            lo, hi = int(0.1 * (len(y) - W)), int(0.9 * (len(y) - W))
            wins = [y[s:s + W] for s in np.linspace(lo, hi, N_WIN).astype(int)]
        e = self.model.get_audio_features(**self.proc(audios=wins, sampling_rate=SR, return_tensors="pt"))
        v = torch.nn.functional.normalize(e, dim=-1).mean(0)
        return torch.nn.functional.normalize(v, dim=0).numpy()

    def tags(self, emb: np.ndarray, lang_pick) -> list[tuple[str, str, float]]:
        """Әр топтан ең сәйкес сипаттама: (топ атауы, сипаттама, топ ішіндегі ықтималдық)."""
        out = []
        for group, items in TAG_GROUPS.items():
            T = self.text([p for _, p in items])
            logits = self.scale * (T @ emb)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            k = int(p.argmax())
            out.append((lang_pick(*group), lang_pick(*items[k][0]), float(p[k])))
        return out


def library_files(root: Path = LIBRARY) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.suffix.lower() in AUDIO_EXT)


def build_index(clap: Clap, files: list[Path], log=print) -> None:
    """Кітапхана векторлары; әр 25 әннен кейін сақталады — үзілсе, жалғасады."""
    import librosa
    names, paths, E = [], [], []
    if INDEX.exists():
        with np.load(INDEX, allow_pickle=False) as z:
            names, paths, E = list(z["names"]), list(z["paths"]), list(z["emb"])
    done = set(paths)
    todo = [f for f in files if str(f) not in done]
    log(f"CLAP индексі: барлығы {len(files)}, дайын {len(done)}, қалды {len(todo)}")
    t0 = time.time()
    for i, f in enumerate(todo, 1):
        try:
            y, _ = librosa.load(str(f), sr=SR, mono=True, duration=600)
        except Exception:                                              # мыс. M4A — libsndfile оқымайды
            try:
                from .features import load_uploaded_audio
                with open(f, "rb") as fh:
                    y = load_uploaded_audio(fh, sr=SR, duration_sec=600)
            except Exception as e:
                log(f"  оқылмады: {f.name} ({type(e).__name__})")
                continue
        names.append(f.stem); paths.append(str(f)); E.append(clap.audio(y, SR))
        if i % 25 == 0 or i == len(todo):
            tmp = INDEX.with_name(INDEX.stem + ".tmp.npz")
            np.savez(tmp, names=np.array(names), paths=np.array(paths), emb=np.stack(E).astype(np.float32))
            _replace(tmp, INDEX)
            log(f"  {i}/{len(todo)} ({time.time() - t0:.0f} с)")


def _replace(tmp: Path, dst: Path, tries: int = 20) -> None:
    """Windows-та файлды OneDrive не басқа процесс уақытша бұғаттауы мүмкін — бірнеше рет қайталанады."""
    for k in range(tries):
        try:
            tmp.replace(dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(1.5)


def load_index() -> dict | None:
    if not INDEX.exists():
        return None
    with np.load(INDEX, allow_pickle=False) as z:              # файл жабылады (Windows-та бұғаттамау үшін)
        return {"names": list(z["names"]), "paths": list(z["paths"]), "emb": np.array(z["emb"])}


def search(index: dict, q: np.ndarray, k: int = 5) -> list[tuple[str, str, float]]:
    s = index["emb"] @ q
    return [(index["names"][i], index["paths"][i], float(s[i])) for i in np.argsort(-s)[:k]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CLAP: кітапхананың мәтінмен іздеу индексі")
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    build_index(Clap(), library_files(), lambda s: print(s, flush=True))
