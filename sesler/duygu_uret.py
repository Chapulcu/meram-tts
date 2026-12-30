"""Bir sesin gülme, iç çekme ve ünlem kayıtlarını (duygu.py) üretir: VoxCPM2 etiketi + o sesin referans kaydı.

Her etiketten birkaç aday üretilir, ilk ses öbeği (etiketin kendisi) kırpılıp adaylar klasörüne yazılır; seçim ayrı
yapılır (sec komutu), çünkü her aday temiz çıkmıyor.

    .venv/bin/python duygu_uret.py uret --ref secilen/erkek.wav --metin "kayıtta söylenen" --cikti /tmp/adaylar
    .venv/bin/python duygu_uret.py sec --cikti /tmp/adaylar --ses erkek gulme=1,3 ic_cekme=2,4 ...
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

HEDEF = Path(__file__).parent / "duygu"
ETIKETLER = {   # tür: (metin, öbek içinde izin verilen en uzun sessizlik)
    "gulme": ("[laughing]", 0.3), "ic_cekme": ("[sigh] Of...", 0.14),
    "sasirma": ("[Surprise-wa] ... Bunu beklemiyordum.", 0.14), "dusunme": ("[Uhm] ... Emin değilim.", 0.14),
    "hosnutsuz": ("[Dissatisfaction-hnn] ... Yine geç kaldılar.", 0.14), "sus": ("[Shh] ... Bebek uyuyor.", 0.14)}
SEVIYE = {"gulme": 0.09, "ic_cekme": 0.055, "sasirma": 0.10, "dusunme": 0.06, "hosnutsuz": 0.06, "sus": 0.035}


def zarf(y, n):
    return np.sqrt((y[:len(y) // n * n].reshape(-1, n) ** 2).mean(1))


def ilk_obek(y, sr, ara):
    """Kaydın ilk ses öbeği ve öbeğin ardından başka ses gelip gelmediği"""
    n = int(sr * 0.02)
    dolu = np.where(zarf(y, n) > 0.0045)[0]
    if not len(dolu):
        return y[:0], False
    son = dolu[0]
    for k in dolu[1:]:
        if (k - son) * 0.02 > ara:
            break
        son = k
    return y[max(0, dolu[0] * n - int(0.03 * sr)):(son + 1) * n + int(0.06 * sr)], son != dolu[-1]


def uret(a):
    import torch
    from voxcpm import VoxCPM
    a.cikti.mkdir(parents=True, exist_ok=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="mps")
    sr = model.tts_model.sample_rate
    for tur in a.tur or ETIKETLER:
        metin, ara = ETIKETLER[tur]
        for t in range(a.ilk, a.ilk + a.adet):
            torch.manual_seed(t)
            y = np.asarray(model.generate(text=metin, reference_wav_path=a.ref, prompt_wav_path=a.ref, prompt_text=a.metin,
                                          cfg_value=2.0, inference_timesteps=10), dtype=np.float32)
            z, devam = ilk_obek(y, sr, ara)
            if not len(z):
                continue
            guc = np.abs(np.fft.rfft(z)) ** 2
            tiz = guc[np.fft.rfftfreq(len(z), 1 / sr) > 2500].sum() / guc.sum()
            sf.write(a.cikti / f"{tur}_{t}.wav", z, sr)
            print(f"{tur}_{t}\t{len(z) / sr:.2f} sn\trms {np.quantile(zarf(z, int(sr * .02)), .95):.3f}\ttiz {tiz:.2f}"
                  f"\t{'ardından söz' if devam else 'tek öbek'}", flush=True)


def sec(a):
    klasor = HEDEF / a.ses
    klasor.mkdir(parents=True, exist_ok=True)
    for s in a.secim:
        tur, nolar = s.split("=")
        for eski in klasor.glob(f"{tur}_*.wav"):
            eski.unlink()
        for i, no in enumerate(nolar.split(","), 1):
            y, sr = sf.read(a.cikti / f"{tur}_{no}.wav", dtype="float32")
            g, c = int(0.01 * sr), int(0.05 * sr)
            y[:g] *= np.linspace(0, 1, g)
            y[-c:] *= np.linspace(1, 0, c)
            y *= min(a.kazanc * SEVIYE[tur] / np.quantile(zarf(y, int(sr * 0.02)), 0.95), 0.7 / np.abs(y).max(), 4)
            sf.write(klasor / f"{tur}_{i}.wav", y, sr, subtype="PCM_16")
    print(klasor, len(list(klasor.glob("*.wav"))), "kayıt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = p.add_subparsers(required=True)
    u = alt.add_parser("uret")
    u.add_argument("--ref", required=True)
    u.add_argument("--metin", required=True, help="referans kayıtta söylenen metin")
    u.add_argument("--cikti", type=Path, required=True)
    u.add_argument("--adet", type=int, default=5)
    u.add_argument("--ilk", type=int, default=1, help="ilk tohum; yeni aday istenince ilerlet")
    u.add_argument("--tur", nargs="*", choices=list(ETIKETLER), help="yalnızca bu türler")
    u.set_defaults(is_=uret)
    s = alt.add_parser("sec")
    s.add_argument("--cikti", type=Path, required=True)
    s.add_argument("--ses", required=True, help="ses_kaydi.py'deki kimlik")
    s.add_argument("--kazanc", type=float, default=1.0, help="seviyeler Elif'e göre; daha yüksek konuşan seste artır")
    s.add_argument("secim", nargs="+", help="tür=aday,aday")
    s.set_defaults(is_=sec)
    a = p.parse_args()
    a.is_(a)
