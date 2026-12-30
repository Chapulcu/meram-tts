"""İnce ayarlı akustik model için örnekleyici: istenen adım sayısı ve yönlendirme (CFG) ile seslendirme.

EMA paketinin örnekleyicisi damıtılmış öğrenciye özel: dört anda latenti tahmin edip yeniden gürültüler,
yönlendirme yok. Düz akış eşlemeyle ince ayarlanan model çok adımlı Euler'le daha iyi sonuç veriyor;
koşul bırakmayla eğitildiyse yönlendirme de kullanılabilir:
    v = v_metinsiz + w · (v_metinli - v_metinsiz)      (w = 1: yönlendirme yok)

Süreler ve zaman çizelgesi paketin kendi yolundan (Engine.plan) gelir; yalnızca latent üretimi değişir.

    from ornekle import Seslendirici
    s = Seslendirici("akustik/agirliklar/ema_kadin.pt", "agirliklar/decoder_kadin.pt")
    ses = s("Merhaba, nasılsınız?", adim=16, yonlendirme=2.0)    # 48 kHz numpy dizisi
"""

import random
import re

import numpy as np
import torch
from ema_lightning import EMA
from ema_lightning.audio import Resampler
from ema_lightning.chunker import SENTENCE_PAUSE
from ema_lightning.decoder import load_decoder
from ema_lightning.frontend import Frontend
from ema_lightning.model import load_acoustic, rope

# Streamlit uygulamasının da kullandığı en iyi ayar. İlk ince ayarlı sesle (8,5 saat veri) 50 doğrulama cümlesinde
# (cfg_dene.py) hedefle aynı: harf hatası %0,6, perde oynaklığı 3,51 yt, düzenlilik 0,684. 16 adım çok yakın,
# iki kat hızlı; 32 adımda bile M4 Max'te 8,7 sn ses ~115 ms (76x gerçek zaman).
# Sıcaklık 0,7 -> 1,0 ve yönlendirme 2 -> 3: kısa hecelerin yutulması azaldı (deneyler/sinav, dört seste telefon).
EN_IYI = {"adim": 32, "yonlendirme": 3.0, "sicaklik": 1.0, "sway": -1.0}


# okunus.py'nin uzatma işareti: tek başına okunan harfin üçe katlanmış ünlüsü ("on iki beee" -> 12/B). Eğitim verisinde
# sayıdan sonra tek harf yok; model onu 160 ms'de geçiyor ve harf yutuluyor. Hece "bee" diye okutulur, ünsüzü ve ünlüsü
# UZATMA katına çıkarılır. Ölçüldü: ünsüz daha çok uzarsa "be" "ve"ye kayıyor; virgülle duraklatınca tonlama düşüyor,
# hece sönüyor. SUS harfin önüne ve ardına sessizlik koyar; kulakta kesilme gibi duyulduğu için kapalı (0).
ISARET = re.compile(r"(?<!\w)([^\W\d_]?([aeıioöuü]))\2\2(?!\w)")
UZATMA, SUS = {"ünsüz": 1.5, "ünlü": 2.0}, (0.0, 0.0)     # sus: harften önce, sonra (sn)


# Cümle arasında duyulan sessizlik (sn): cümlenin harf sayısıyla uzar, tohumla biraz oynar. Sabit 0,3 sn eklemek,
# parçanın kendi baş ve son sessizliğiyle hep 0,5-0,6 sn ediyordu; model cümleleri birlikte okurken ~0,4 bırakıyor.
CUMLE_SONU = re.compile(r"(?<=[.!?]) ")
ARA_KISA, ARA_UZUN, ARA_HARF, ARA_OYNAMA = 0.32, 0.46, 120, 0.12
PARCA_BASI = 0.10     # üretilen parçanın başındaki ortalama sessizlik (sn)


def cumlelere_ayir(engine, parcalar):
    """Paket cümleleri ~10 sn'lik gruplarda okutur; grubun ortasındaki cümlenin başı bozuluyor ("randevunuz" ->
    "randevuz"). Her cümle ayrı parça olunca düzeliyor."""
    cikti = []
    for p in parcalar:
        cumleler = CUMLE_SONU.split(p.text)
        cikti += [engine.piece(c, p.pause if i == len(cumleler) - 1 else SENTENCE_PAUSE, p.seed)
                  for i, c in enumerate(cumleler)]
    return cikti


def ara(p, ses, hiz, tohum):
    """Parçadan sonra eklenecek sessizlik (sn). Cümle sonunda, parçanın kendi son sessizliği hedeften düşülür."""
    if p.pause != SENTENCE_PAUSE:
        return p.pause     # metnin sonu (0) ya da uzun cümlenin ortasından bölünmesi
    hedef = ARA_KISA + (ARA_UZUN - ARA_KISA) * min(1.0, sum(c.isalpha() for c in p.text) / ARA_HARF)
    hedef *= 1 + ARA_OYNAMA * (2 * random.Random(tohum).random() - 1)
    e = ses[:ses.numel() // 480 * 480].reshape(-1, 480).square().mean(-1).sqrt()
    dolu = (e > torch.quantile(e, 0.95) * 10 ** (-35 / 20)).nonzero()
    son = (e.numel() - 1 - int(dolu[-1])) * 0.01 if dolu.numel() else 0.0
    return max(0.0, hedef / hiz - son - PARCA_BASI)


def isaretleri_ayir(engine, parca):
    """(işaretsiz parça, uzatılacak kelimelerin sıraları)"""
    kelimeler = parca.text.split(" ")
    uzat = [i for i, k in enumerate(kelimeler) if ISARET.search(k)]
    if not uzat:
        return parca, []
    return engine.piece(" ".join(ISARET.sub(r"\1\2", k) for k in kelimeler), parca.pause, parca.seed), uzat


def uzat_kelimeler(p, sira):
    """Engine.plan'dan geçmiş parçada verilen kelimelerin harflerini uzatır ve kare çizelgesini yeniden kurar."""
    kat = torch.tensor([UZATMA["ünlü" if c in "aeıioöuü" else "ünsüz"] if c.isalpha() else 1.0 for c in p.text])
    kat[~torch.isin(p.cw.cpu(), torch.tensor(sira))] = 1.0
    p.dur = p.dur * kat.to(p.dur.device)
    n = torch.bincount(p.fw, minlength=int(p.cw[-1]) + 1)
    for w in sira:
        n[w] = max(1, round(float(p.dur[(p.cw == w).to(p.dur.device)].sum())))
    p.fw = torch.repeat_interleave(torch.arange(n.numel()), n)
    p.fp = ((torch.arange(p.fw.numel()) - (n.cumsum(0) - n)[p.fw]).double() / n[p.fw].double()).float()


def en_sessiz(ses, kesim, pay=2880, pencere=480):
    """Kelime sınırının ±60 ms çevresindeki en sessiz an; sessizlik sesin ortasına değil buraya konur."""
    a, b = max(0, kesim - pay), min(ses.numel(), kesim + pay)
    if b - a < pencere:
        return kesim
    return a + int(ses[a:b].unfold(0, pencere, 48).square().mean(-1).argmin()) * 48 + pencere // 2


def sus_ekle(ses, p, sira, ornek_kare):
    """Uzatılan kelimelerin önüne ve ardına SUS kadar sessizlik koyar (10 ms yumuşak geçişle). Cümlenin başına,
    sonuna ve noktalama işaretinin ardına konmaz; orada duraklama zaten var."""
    inis = torch.linspace(1, 0, 480)
    kelimeler, yerler = p.text.split(" "), {}
    for w in sira:
        for sinir, sn in ((w, SUS[0]), (w + 1, SUS[1])):
            if sn > 0 and 0 < sinir < len(kelimeler) and kelimeler[sinir - 1][-1:] not in ",.;:!?":
                yerler[sinir] = max(sn, yerler.get(sinir, 0))
    for sinir in sorted(yerler, reverse=True):
        kesim = en_sessiz(ses, int((p.fw < sinir).sum()) * ornek_kare)
        if not 480 <= kesim <= ses.numel() - 480:
            continue
        sol, sag = ses[:kesim].clone(), ses[kesim:].clone()
        sol[-480:] *= inis
        sag[:480] *= inis.flip(0)
        ses = torch.cat([sol, torch.zeros(int(yerler[sinir] * 48000)), sag])
    return ses


SAYI = re.compile(r"(?:(?:sıfır|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan|yüz)+)"
                  r"(?:['’]?\w{0,4})?[,.]?")
BOSLUK = {"sayı": 0.12, "düz": 0.10}     # cümle içinde izin verilen en uzun sessizlik (sn): sayılar arası, noktalamasız


def bosluk_kirp(ses, p):
    """Numara okunurken araya giren kesilmeyi giderir: iki sayı sözcüğünün arasındaki ("…otuz iki, yüzyirmi üç…") ve
    noktalama olmayan yerdeki uzun sessizlikler BOSLUK kadar kısalır. Sözcüklere ve öbür virgüllere dokunmaz."""
    kelimeler, ornek_kare = p.text.split(" "), ses.numel() // p.frames
    if not any(SAYI.fullmatch(k) for k in kelimeler):
        return ses
    e = ses[:ses.numel() // 240 * 240].reshape(-1, 240).square().mean(-1).sqrt()
    sessiz = (e < torch.quantile(e, 0.95) * 10 ** (-35 / 20)).tolist()
    sinir = [int((p.fw < w).sum()) * ornek_kare for w in range(1, len(kelimeler))]
    dolu = [i for i, x in enumerate(sessiz) if not x]
    kesilecek, i = [], dolu[0] if dolu else 0
    while dolu and i <= dolu[-1]:
        j = i
        while sessiz[j]:
            j += 1
        a, b = i * 240, j * 240
        if b - a > 0.10 * 48000 and sinir:
            w = min(range(len(sinir)), key=lambda k: max(a - sinir[k], sinir[k] - b, 0))     # sessizliğin sözcük sınırı
            sol, sag = kelimeler[w], kelimeler[w + 1]
            if max(a - sinir[w], sinir[w] - b, 0) < 0.12 * 48000:
                tur = "sayı" if SAYI.fullmatch(sol) and SAYI.fullmatch(sag) else "düz" if sol[-1:] not in ",.;:!?" else None
                if tur and (fazla := b - a - int(BOSLUK[tur] * 48000)) > 0:
                    orta = (a + b) // 2
                    kesilecek.append((orta - fazla // 2, orta - fazla // 2 + fazla))
        i = max(j, i + 1)
    for a, b in reversed(kesilecek):     # sessizliğin ortası çıkar, uçlar 5 ms'de birbirine geçer
        n = min(240, a, ses.numel() - b)
        inis = torch.linspace(1, 0, n)
        ses = torch.cat([ses[:a - n], ses[a - n:a] * inis + ses[b - n:b] * inis.flip(0), ses[b:]])
    return ses


def anlar(adim, sway):
    """Euler adımlarının zaman noktaları. sway < 0 adımları başa (kaba yapının kurulduğu yere) yığar
    (F5-TTS'teki "sway sampling"); sway = 0 eşit aralık."""
    u = torch.linspace(0, 1, adim + 1)
    return (u + sway * (torch.cos(torch.pi / 2 * u) - 1 + u)).tolist()


@torch.no_grad()
def latent(model, p, cihaz, adim=16, yonlendirme=1.0, yontem="euler", tohum=0, sicaklik=1.0, sway=0.0):
    """Engine.plan'dan geçmiş bir parçanın latentleri [T, 64]. sicaklik başlangıç gürültüsünü ölçekler."""
    m = torch.ones(1, p.letters, dtype=torch.bool, device=cihaz)
    h, dur = p.h[None].to(cihaz), p.dur[None].to(cihaz)
    cw, wstart = p.cw[None].to(cihaz), p.wstart[None].to(cihaz)
    fw, fp = p.fw[None].to(cihaz), p.fp[None].to(cihaz)
    c = dur.clamp(min=1e-4) * m
    done = c.cumsum(-1)
    before = done - c
    word = cw.clamp(min=0)
    total = torch.zeros_like(c).scatter_add_(1, word, c).gather(1, word)
    cp = ((done - before.gather(1, wstart) - 0.5 * c) / total.clamp(min=1e-8)).clamp(0.0, 1.0) * m
    cond = model.aligner(h, cw, cp, fw, fp, m, cw.shape[1])
    T = fw.shape[1]
    cos, sin = rope(torch.arange(T, device=cihaz), model.dh)
    fmask = torch.ones(1, T, dtype=torch.bool, device=cihaz)
    g = torch.Generator().manual_seed(tohum)

    def hiz(x, t):
        tt = torch.full((1,), t, device=cihaz)
        if yonlendirme == 1.0:
            return model.backbone(x, cond, tt, fmask, cos, sin)
        v = model.backbone(torch.cat([x, x]), torch.cat([cond, torch.zeros_like(cond)]), tt.repeat(2),
                           fmask.repeat(2, 1), cos, sin)
        metinli, metinsiz = v.chunk(2)
        return metinsiz + yonlendirme * (metinli - metinsiz)

    x = sicaklik * torch.randn(1, T, model.latent_dim, generator=g).to(cihaz)
    if yontem == "euler":
        t = anlar(adim, sway)
        for a, b in zip(t[:-1], t[1:]):
            x = x + hiz(x, a) * (b - a)
        return x[0]
    # "yeniden": EMA'nın kendi örnekleyicisi (latenti tahmin et, sonraki anın gürültüsüyle karıştır)
    noktalar = [k / adim for k in range(adim)]
    for k, t in enumerate(noktalar):
        x1 = x + (1 - t) * hiz(x, t)
        if k + 1 < len(noktalar):
            x = (1 - noktalar[k + 1]) * torch.randn(x.shape, generator=g).to(cihaz) + noktalar[k + 1] * x1
    return x1[0]


class Seslendirici:
    def __init__(self, akustik, cozucu, cihaz=None):
        self.cihaz = torch.device(cihaz or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model = load_acoustic(akustik, self.cihaz)
        self.cozucu = load_decoder(cozucu, self.cihaz)
        self.tts = EMA._from_parts(self.model, self.cozucu, Frontend(self.model.vocab), self.cihaz)

    @torch.no_grad()
    def parcalar(self, metin, adim=16, yonlendirme=1.0, yontem="euler", hiz=1.0, tohum=0, sicaklik=1.0, sway=0.0,
                 sample_rate=48000):
        """Metni parça parça seslendirir: her parça (bir cümle, en çok ~10 sn) hazır olunca verilir.
        Akış için: ilk ses, metnin tamamı bitmeden çalmaya başlayabilir."""
        parcalar = self.tts._pieces(metin, hiz, tohum)
        if not parcalar:
            return
        parcalar = cumlelere_ayir(self.tts._engine, parcalar)
        parcalar, uzatilan = zip(*(isaretleri_ayir(self.tts._engine, p) for p in parcalar))
        self.tts._engine.plan(parcalar, hiz)
        for p, sira in zip(parcalar, uzatilan):
            if sira:
                uzat_kelimeler(p, sira)
        r = Resampler(sample_rate) if sample_rate != 48000 else None  # paketin kendi süzgeci, say() ile aynı yol
        for i, p in enumerate(parcalar):
            z = latent(self.model, p, self.cihaz, adim, yonlendirme, yontem, tohum + i, sicaklik, sway)
            ses = self.cozucu(z.T[None].contiguous()).reshape(-1).float().cpu()
            if uzatilan[i]:
                ses = sus_ekle(ses, p, uzatilan[i], ses.numel() // p.frames)
            ses = bosluk_kirp(ses, p)
            if (sn := ara(p, ses, hiz, tohum + i)) > 0:
                ses = torch.cat([ses, torch.zeros(int(sn * 48000))])
            yield (r.push(ses) if r else ses).numpy()
        if r and (kuyruk := r.flush()) is not None and kuyruk.numel():
            yield kuyruk.numpy()

    def __call__(self, metin, **ayar):
        sesler = list(self.parcalar(metin, **ayar))
        return np.concatenate(sesler) if sesler else np.zeros(0, dtype=np.float32)


def ses_ozellikleri(x, sr=48000):
    """(ortanca perde Hz, perde oynaklığı yarım ton, düzenlilik 0-1). Basit öz ilinti, 40 ms kareler.

    Perde oynaklığı tonlamanın canlılığını ölçer: düşükse ses tekdüze ("robotik") duyulur.
    Düzenlilik sesli karelerde periyodikliğin gücü: harmonikler bulanıklaştıkça düşer.
    """
    from scipy.signal import resample_poly  # yalnızca ölçüm için; uygulama scipy olmadan çalışsın

    x = resample_poly(x, 16000, sr)
    pencere, f0, duzen = 640, [], []
    for s in range(0, len(x) - pencere, pencere // 2):
        p = x[s:s + pencere] - x[s:s + pencere].mean()
        if (p ** 2).mean() < 1e-4:
            continue
        r = np.correlate(p, p, "full")[pencere - 1:]
        a, b = 16000 // 400, 16000 // 60
        k = a + int(np.argmax(r[a:b]))
        if r[k] > 0.4 * r[0]:
            f0.append(16000 / k)
            duzen.append(r[k] / r[0])
    if len(f0) < 3:
        return float("nan"), float("nan"), float("nan")
    yarim_ton = 12 * np.log2(np.array(f0) / np.median(f0))
    return float(np.median(f0)), float(np.std(yarim_ton)), float(np.mean(duzen))
