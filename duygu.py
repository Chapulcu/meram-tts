"""Metindeki [gülme], [iç çekme], [şaşırma] gibi etiketlerin yerine hazır ses koyar (deneme).

EMA'nın dağarcığında yalnızca harf ve noktalama var; gülmeyi kendisi üretemez. Bu yüzden metin etiketlerden bölünür,
sözler modelle okutulur, araya aynı sesin sesler/duygu/<ses>/<tür>_<n>.wav kayıtlarından biri girer.
Kaydı olmayan seslerde etiket okunmadan atlanır.
"""

import random
import re
import wave
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).parent / "sesler/duygu"
TURLER = {"gülme": "gulme", "gülüş": "gulme", "kahkaha": "gulme", "laughing": "gulme",
          "iç çekme": "ic_cekme", "iç çekiş": "ic_cekme", "sigh": "ic_cekme",
          "şaşırma": "sasirma", "vaa": "sasirma",
          "düşünme": "dusunme", "hmm": "dusunme",
          "hoşnutsuzluk": "hosnutsuz", "hıh": "hosnutsuz",
          "susturma": "sus", "şşş": "sus"}
GOSTER = ["gülme", "iç çekme", "şaşırma", "düşünme", "hoşnutsuzluk", "susturma"]     # arayüzde önerilenler
ETIKET = re.compile(r"\[\s*(" + "|".join(TURLER).replace("i", "[iİ]").replace("ı", "[ıI]") + r")\s*\]", re.IGNORECASE)
ONCE, SONRA = 0.18, 0.15     # kaydın önündeki ve ardındaki ek sessizlik (sn)


def bol(metin):
    """[("söz", metin) | ("ses", tür), ...] sırasıyla"""
    cikti, son = [], 0
    for m in ETIKET.finditer(metin):
        cikti += [("söz", metin[son:m.start()]), ("ses", TURLER[m[1].replace("İ", "i").replace("I", "ı").lower()])]
        son = m.end()
    cikti.append(("söz", metin[son:]))
    return [(t, x) for t, x in cikti if t == "ses" or any(c.isalnum() for c in x)]


def kayitlar(ses, tur):
    return sorted((KLASOR / ses).glob(f"{tur}_*.wav"))


def oku(yol, ornekleme):
    with wave.open(str(yol)) as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if sr != ornekleme:
        import torch
        from ema_lightning.audio import Resampler
        r = Resampler(ornekleme)     # kayıtlar 48 kHz
        parca = [r.push(torch.from_numpy(x.copy())), r.flush()]
        x = np.concatenate([p.numpy() for p in parca if p is not None and p.numel()])
    return x


def seslendir(tts, metin, tohum=0, ornekleme=48000, **ayar):
    parcalar = bol(metin)
    if not any(t == "ses" for t, _ in parcalar):
        return tts.seslendir(ETIKET.sub(" ", metin), tohum=tohum, ornekleme=ornekleme, **ayar)
    rnd, son_kayit, cikti = random.Random(tohum), {}, []
    sus = lambda sn: np.zeros(int(sn * ornekleme), dtype=np.float32)
    for i, (t, x) in enumerate(parcalar):
        if t == "söz":
            cikti.append(tts.seslendir(x, tohum=(tohum + 101 * i) % 2**31, ornekleme=ornekleme, **ayar))
            continue
        aday = kayitlar(tts.ses.kimlik, x)
        if not aday:
            continue
        if len(aday) > 1:     # aynı kayıt art arda çalmasın
            aday = [a for a in aday if a != son_kayit.get(x)]
        son_kayit[x] = secilen = rnd.choice(aday)
        cikti += [sus(ONCE if cikti else 0), oku(secilen, ornekleme), sus(SONRA)]
    return np.concatenate(cikti).astype(np.float32) if cikti else sus(0)
