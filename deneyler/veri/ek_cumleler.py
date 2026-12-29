"""Ek eğitim cümleleri: ana derlemde olmayan ya da az geçen okunuşlar (cumleler.tsv'de sayıdan sonra tek harf yok).

    kapı no + harf   numara on iki be daire yedi        plaka     otuz beş a be ce yüz yirmi üç
    randevu          Randevunuz on iki Mart günü…       telefon   sıfır beş yüz otuz iki, yüz yirmi üç…
    kısaltma, kesir  es em esle, yarısı, dörtte üçü

"anahtar" sütunu denetimde aynen duyulması gereken parçadır: "be" yerine "ve" tek harflik hatadır, genel eşikten geçer.

    .venv/bin/python veri/ek_cumleler.py        # deneyler klasöründe; çıktı: veri/ek_cumleler.tsv
"""
import random
import sys
from pathlib import Path

KLASOR = Path(__file__).parent
sys.path.insert(0, str(KLASOR.parent.parent))
from okunus import HARF, _oku, _sayi  # noqa: E402

R = random.Random(7)
AGIRLIK = {"a": 5, "b": 9, "c": 6, "d": 4, "e": 4, "f": 3, "g": 2, "h": 3, "k": 2, "l": 1, "m": 1, "n": 1, "p": 1, "r": 1,
           "s": 1, "t": 1}
YERLER = ["Bornova, İzmir", "Karşıyaka, İzmir", "Buca, İzmir", "Kadıköy, İstanbul", "Üsküdar, İstanbul", "Çankaya, Ankara",
          "Nilüfer, Bursa", "Meram, Konya", "Selçuklu, Konya", "Serdivan, Sakarya", "Muratpaşa, Antalya", "Odunpazarı, Eskişehir"]
MAHALLE = ["Karşıyaka", "Atatürk", "Cumhuriyet", "Yenişehir", "Bahçelievler", "Fatih", "Kültür", "Barbaros", "Zafer", "Hürriyet"]
SOKAK = ["Gül Sokak", "Lale Sokak", "Çınar Sokak", "Atatürk Caddesi", "İnönü Caddesi", "İstasyon Caddesi", "Okul Sokak"]
AYLAR = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
GUNLER = "Pazartesi Salı Çarşamba Perşembe Cuma Cumartesi".split()


def harf():
    return HARF[R.choices(list(AGIRLIK), AGIRLIK.values())[0]]


def sayi(a, b):
    return _oku(str(R.randint(a, b)))


def adres():
    no = f"{sayi(1, 99)} {harf()}"
    ara = R.choice([" ", " ", ", "])
    sok = R.choice([R.choice(SOKAK), f"{sayi(100, 1999)} Sokak"])
    return R.choice([
        f"Adresimiz {R.choice(MAHALLE)} Mahallesi {sok} numara {no}{ara}daire {sayi(1, 30)}, {R.choice(YERLER)}.",
        f"{R.choice(MAHALLE)} Mahallesi, numara {no}{ara}daire {sayi(1, 30)}, {R.choice(YERLER)}.",
        f"Kargonuz {sok} numara {no}{ara}kat {sayi(1, 9)} adresine teslim edildi.",
        f"Siparişiniz {sok} numara {no} adresine gönderildi.",
        f"Ofisimiz {sok} üzerinde, numara {no}.",
        f"Kapı numaramız {no}, {R.choice(YERLER)}.",
        f"Toplantı {no} numaralı salonda yapılacak.",
    ]), no


def plaka():
    p = f"{_sayi(f'{R.randint(1, 81):02d}')} {' '.join(harf() for _ in range(R.choice([2, 3, 3])))} {_sayi(str(R.randint(10, 999)))}"
    return R.choice([f"Kargonuz {p} plakalı araçla yola çıktı.", f"{p} plakalı aracın sahibi danışmaya gelsin.",
                     f"Aracınızın plakası {p} olarak kaydedildi."]), p


def randevu():
    kelime = R.choice(["Randevunuz", "Randevunuz", "Randevunuzu", "Randevunuza"])
    tarih = f"{sayi(1, 30)} {R.choice(AYLAR)}"
    saat = f"saat {sayi(8, 19)} {R.choice(['otuzda', 'on beşte', 'kırk beşte', 'yirmide'])}"
    if kelime == "Randevunuz":
        return R.choice([f"Randevunuz {tarih} günü, {saat}.", f"Randevunuz {tarih} {R.choice(GUNLER)} günü {saat}.",
                         f"Randevunuz {tarih} iki bin yirmi altı günü, {saat}.", f"Randevunuz onaylandı, {tarih} günü bekliyoruz."]), kelime
    if kelime == "Randevunuzu":
        return R.choice([f"Randevunuzu {tarih} gününe aldık.", "Randevunuzu iptal etmek ister misiniz?",
                         f"Randevunuzu {tarih} günü için oluşturdum."]), kelime
    return R.choice([f"Randevunuza {sayi(5, 50)} dakika kaldı.", "Randevunuza gelirken kimliğinizi yanınıza alın."]), kelime


def telefon():
    alan = "sıfır " + _sayi(str(R.choice([532, 532, 533, 535, 542, 544, 552, 555, 505, 506, 212, 232, 312, 850])))
    t = ", ".join([alan, _sayi(str(R.randint(100, 999))), _sayi(f"{R.randint(0, 99):02d}"), _sayi(f"{R.randint(0, 99):02d}")])
    return R.choice([f"Bize {t} numarasından ulaşabilirsiniz.", f"Telefon numaram {t}.",
                     f"{t[0].upper() + t[1:]} numaralı telefonu arayın."]), alan


def diger():
    s = R.choice(["es em es", "es em esle", "es em esi"])
    ad = R.choice(["un", "su", "şeker", "süt"])
    ad2 = R.choice(["su", "un", "yağ"])
    k = R.choice(["dörtte üçü", "üçte biri", "üçte ikisi", "beşte ikisi", "dörtte biri"])
    return R.choice([
        ({"es em es": R.choice(["Size bir es em es gönderdik.", "Telefonunuza es em es geldi mi?", "Es em es onayı gerekiyor."]),
          "es em esle": R.choice(["Bilgiler es em esle gönderilecek.", "Şifreniz es em esle iletildi."]),
          "es em esi": R.choice(["Gelen es em esi silmeyin.", "Bu es em esi kimseyle paylaşmayın."])}[s], s),
        (f"Tarifin yarısı {ad}, {k} {ad2}.", k), (f"Karışımın {k} {ad2}, gerisi {ad}.", k)])


def main():
    satirlar, gorulen = [], set()
    for tur, uret, adet in (("ek_adres", adres, 430), ("ek_plaka", plaka, 130), ("ek_randevu", randevu, 150),
                            ("ek_telefon", telefon, 120), ("ek_diger", diger, 70)):
        n = deneme = 0
        while n < adet and deneme < adet * 40:
            deneme += 1
            cumle, anahtar = uret()
            cumle = cumle[0].replace("i", "İ").upper() + cumle[1:]
            if cumle in gorulen:
                continue
            gorulen.add(cumle)
            satirlar.append((tur, cumle, anahtar))
            n += 1
    R.shuffle(satirlar)
    with open(KLASOR / "ek_cumleler.tsv", "w", encoding="utf-8") as f:
        f.write("id\tkaynak\tmetin\tokunus\tanahtar\n")
        for i, (tur, cumle, anahtar) in enumerate(satirlar):
            f.write(f"{900000 + i}\t{tur}\t{cumle}\t{cumle}\t{anahtar}\n")
    print(f"{len(satirlar)} cümle: {KLASOR / 'ek_cumleler.tsv'}")


if __name__ == "__main__":
    main()
