"""okunus.py kuralları:  .venv/bin/python -m unittest test_okunus"""
import unittest

import okunus

BEKLENEN = {
    "No:12/B D:7 Kat: 3.": "numara oniki beee daire yedi kat üç.",
    "Bornova/İzmir": "Bornova, İzmir",
    "ve/veya": "ve veya",
    "90 km/sa": "doksan kilometre saat",
    "Tarifin 1/2'si un, 3/4'ü su.": "Tarifin yarısı un, dörtte üçü su.",
    "1/4'ünü verdim": "dörtte birini verdim",
    "1/2'sini, 1/2'sinden, 1/4'ünden, 2/3'ü": "yarısını, yarısından, dörtte birinden, üçte ikisi",
    "14C, 8/A, 3/F": "ondört ceee, sekiz aaa, üç feee",
    "12/B'de": "on iki bede",
    "½'si peşin": "yarısı peşin",
    "7/24 açığız": "yedi yirmi dört açığız",
    "12/03/2026": "on iki Mart iki bin yirmi altı",
    "M'si, D'nin, Z'ye": "mesi, denin, zeye",
    "1990'lı yıllar": "bin dokuz yüz doksanlı yıllar",
    "14.30'da, 3'te": "on dört otuzda, üçte",
    "SMS'le, 5G'ye": "es em esle, beş geye",
    "SMS geldi, sms'i sil": "es em es geldi, es em esi sil",
    "D:14'teyim": "daire on dörtteyim",
    "0212 100 14 26": "sıfır ikiyüzon iki, yüz, on dört yirmi altı",
    "0532 123 45 67": "sıfır beşyüzotuz iki, yüzyirmi üç, kırk beş, altmış yedi",
    "4543 1234 5678 9010": "dört beş dört üç, bir iki üç dört, beş altı yedi sekiz, dokuz sıfır bir sıfır",
    "35 ABC 123": "otuz beş a be ce yüz yirmi üç",
    "Sipariş no 00472.": "Sipariş no sıfır sıfır dört yedi iki.",
    "Karşıyaka Mah. 1734 Sok.": "Karşıyaka Mahallesi bin yedi yüz otuz dört Sokak",
    "D Blok'ta, Blok F, A blok": "deee Blok'ta, Blok feee, aaa blok",
    "Lale Sitesi C Blok Kat: 5": "Lale Sitesi ceee Blok kat beş",
    "XVII. yüzyılda, VIII. Henry, III. Selim": "on yedinci yüzyılda, sekizinci Henry, üçüncü Selim",
    "I. Dünya Savaşı, V. bölüm": "birinci Dünya Savaşı, beşinci bölüm",
    "Mayısın 23ünde, 6sında, 4ten, 80ler, 4üncü, 4ü": "Mayısın yirmi üçünde, altısında, dörtten, seksenler, dördüncü, dördü",
    "Dosya 2025/7/318, karar 2024/96'da": "Dosya iki bin yirmi beş, yedi, üç yüz on sekiz, karar iki bin yirmi dört, doksan altıda",
    "284/3 Sokak, son kullanma 11/2028": "iki yüz seksen dört üç Sokak, son kullanma on bir iki bin yirmi sekiz",
    "5. kata, 21. yüzyıl, 3. oldu": "beşinci kata, yirmi birinci yüzyıl, üçüncü oldu",
    "1734. Sokak, 4. Murat, 100. yıl": "bin yedi yüz otuz dördüncü Sokak, dördüncü Murat, yüzüncü yıl",
    "Paketi 5 kata bıraktık": "Paketi beşinci kata bıraktık",
    "8 katta oturuyoruz, 2 kattan geldi": "sekizinci katta oturuyoruz, ikinci kattan geldi",
    "Fiyat 5 kata çıktı": "Fiyat beş kata çıktı",
    "3 kata kadar, 4 kattan fazla, 2 kat arttı": "üç kata kadar, dört kattan fazla, iki kat arttı",
    "Kat: 5. Daire: 3": "kat beş. daire üç",
    "5.-6. sınıf": "beşinci-altıncı sınıf",
    "Toplam 4 katta, 6 katlı": "Toplam dört katta, altı katlı",
    "Sınıf mevcudu 5. Öğretmen geldi.": "Sınıf mevcudu beş. Öğretmen geldi.",
    "www.ornek.com.tr/kurs": "ve ve ve nokta ornek nokta com nokta te re slaş kurs",
}
DEGISMEZ = ["Ankara'da hava bugün çok güzel.", "Ayşe'nin kitabı masanın üstünde.", "Toplantı saat 14:30'da başlıyor.",
            "Fiyatı 1.299,99 TL, yani %20 indirimli.", "TR33 0006 1005 1978 6457 8413 26", "bilgi@ornek.com.tr",
            "V. Hugo ve I. Newton", "Blok zinciri", "Bu bloklar ağır."]


class Okunus(unittest.TestCase):
    def test_kurallar(self):
        for yazi, beklenen in BEKLENEN.items():
            with self.subTest(yazi=yazi):
                self.assertEqual(okunus._oku(okunus.hazirla(yazi)), beklenen)

    def test_duz_metin_degismez(self):
        for yazi in DEGISMEZ:
            with self.subTest(yazi=yazi):
                self.assertEqual(okunus.hazirla(yazi), yazi)

    def test_uzatma_isareti(self):
        self.assertEqual(okunus.isaretsiz("on iki beee daire, sekiz aaa. Saat beş"), "on iki be daire, sekiz a. Saat beş")

    def test_bos_ve_tuhaf_metin(self):
        for yazi in ("", "/", "'", "////", "1/0", "A'", "99/99/9999", "0" * 40, "1" * 40):
            with self.subTest(yazi=yazi):
                self.assertIsInstance(okunus.hazirla(yazi), str)


if __name__ == "__main__":
    unittest.main()
