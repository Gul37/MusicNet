"""ЖИ детекторына деректер дайындау: data/ai_detect/{real,ai}/*.ogg + manifest.csv.

ai   — SONICS (Rahman et al., 2025) fake_songs: Suno мен Udio тең, әр әннен бір нұсқа
       (fake_XXXXX_suno_0 мен _1 — бір мәтіннің екі генерациясы, екеуі train/test-ке бөлек түсіп кетпесін).
real — SONICS нақты әндерді тек YouTube id ретінде береді, сондықтан нақты класқа өзіміз жинаған
       адам жазған әндер алынады: data/library + data/real_music (ішкі папкалары да қаралады)
       + GTZAN-нан әр жанрдан бірдей сан (ескі 30 с үзінділер нақты класты басып кетпесін).
       ЖИ әндерінің саны нақты әндер санына теңестіріледі.

Әр файлдан ортадағы 30 с алынып, бәрі бірдей OGG Vorbis 16 кГц моноға келтіріледі:
кодек пен жиілік екі класта бірдей болмаса, модель ЖИ-ді емес, файл форматын үйреніп алуы мүмкін.

    python -m src.ai_data --sonics C:/Users/.../Downloads/archive
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .features import SR, load_uploaded_audio

CLIP_SEC = 30.0
OUT = Path("data/ai_detect")
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".au"}


def _convert(job: tuple[str, str]) -> tuple[str, str, float | None, str]:
    src, dst = job
    if Path(dst).exists():                       # қайта іске қосқанда дайын файлдар қайта кодталмайды
        return src, dst, sf.info(dst).duration, ""
    try:
        with open(src, "rb") as f:
            y = load_uploaded_audio(f, sr=SR, duration_sec=600.0)
    except Exception:
        try:
            import librosa
            y, _ = librosa.load(src, sr=SR, mono=True, duration=600.0)
        except Exception as e:
            return src, dst, None, type(e).__name__
    n = int(CLIP_SEC * SR)
    if len(y) > n:
        start = (len(y) - n) // 2
        y = y[start:start + n]
    if len(y) < 5 * SR or np.abs(y).max() < 1e-4:
        return src, dst, None, "тым қысқа немесе үнсіз"
    y = (y / np.abs(y).max() * 0.9).astype(np.float32)          # дыбыс деңгейі де класты аңғартпасын
    sf.write(dst, y, SR, format="OGG", subtype="VORBIS")
    return src, dst, len(y) / SR, ""


def pick_fake(sonics: Path, n: int, rng) -> list[tuple[Path, dict]]:
    rows = list(csv.DictReader(open(sonics / "fake_songs.csv", encoding="utf-8", newline="")))
    rows = [r for r in rows if r["filename"].endswith("_0") and (sonics / "fake_songs" / f"{r['filename']}.mp3").exists()]
    out = []
    for source, k in (("suno", n // 2), ("udio", n - n // 2)):
        part = [r for r in rows if r["source"] == source]
        for i in rng.permutation(len(part))[:k]:   # нақты әндер қосылса, бұрын таңдалғандары сақталады
            r = part[i]
            out.append((sonics / "fake_songs" / f"{r['filename']}.mp3",
                        {"source": f"sonics-{source}", "detail": r["algorithm"]}))
    return out


def pick_real(dirs: list[Path]) -> list[tuple[Path, dict]]:
    out = []
    for d in dirs:
        if not d.exists():
            print(f"  жоқ папка, өткізіп жіберілді: {d}")
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix.lower() in AUDIO_EXT:
                sub = f.parent.relative_to(d).as_posix()
                out.append((f, {"source": d.name, "detail": "" if sub == "." else sub}))
    return out


def pick_gtzan(gtzan: Path, per_genre: int, rng) -> list[tuple[Path, dict]]:
    out = []
    if per_genre <= 0 or not gtzan.exists():
        return out
    for g in sorted(p for p in gtzan.iterdir() if p.is_dir()):
        files = sorted(f for f in g.iterdir() if f.suffix.lower() in AUDIO_EXT)
        for i in sorted(rng.permutation(len(files))[:per_genre]):
            out.append((files[i], {"source": "gtzan", "detail": g.name}))
    return out


def main():
    ap = argparse.ArgumentParser(description="ЖИ детекторына деректер дайындау")
    ap.add_argument("--sonics", required=True, help="fake_songs/ мен fake_songs.csv жатқан папка")
    ap.add_argument("--real", nargs="+", default=["data/library", "data/real_music"],
                    help="адам жазған әндер папкалары")
    ap.add_argument("--gtzan", default="data/gtzan")
    ap.add_argument("--gtzan-per-genre", type=int, default=40, help="0 — GTZAN қолданылмайды")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    real = pick_real([Path(d) for d in a.real]) + pick_gtzan(Path(a.gtzan), a.gtzan_per_genre, rng)
    fake = pick_fake(Path(a.sonics), len(real), rng)
    jobs, meta = [], {}
    for cls, items in (("real", real), ("ai", fake)):
        (OUT / cls).mkdir(parents=True, exist_ok=True)
        for src, info in items:
            dst = OUT / cls / f"{info['source']}__{src.stem}.ogg"
            jobs.append((str(src), str(dst)))
            meta[str(dst)] = {"class": cls, **info, "original": src.name}
    keep = {str(Path(d)) for _, d in jobs}
    stale = [f for c in ("real", "ai") for f in (OUT / c).glob("*.ogg") if str(f) not in keep]
    for f in stale:                                  # бұрынғы таңдаудан қалған файлдар
        f.unlink()
    print(f"real: {len(real)} · ai: {len(fake)} · барлығы {len(jobs)} файл · ескі файл өшірілді: {len(stale)}",
          flush=True)

    rows, bad = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (src, dst, sec, err) in enumerate(ex.map(_convert, jobs, chunksize=4), 1):
            if sec is None:
                bad.append((src, err))
            else:
                rows.append({"file": Path(dst).relative_to(OUT).as_posix(), **meta[dst], "seconds": round(sec, 2)})
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "class", "source", "detail", "original", "seconds"])
        w.writeheader()
        w.writerows(rows)
    for src, err in bad:
        print(f"  оқылмады: {Path(src).name} ({err})")
    by = {}
    for r in rows:
        by[(r["class"], r["source"])] = by.get((r["class"], r["source"]), 0) + 1
    print("Дайын:", ", ".join(f"{c}/{s}: {n}" for (c, s), n in sorted(by.items())))


if __name__ == "__main__":
    main()
