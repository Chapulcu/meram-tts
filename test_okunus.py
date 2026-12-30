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
    "www.ornek.com.tr/kurs": "ve ve ve nokta ornek nokta com nokta te re slaş kurs",
}
DEGISMEZ = ["Ankara'da hava bugün çok güzel.", "Ayşe'nin kitabı masanın üstünde.", "Toplantı saat 14:30'da başlıyor.",
            "Fiyatı 1.299,99 TL, yani %20 indirimli.", "TR33 0006 1005 1978 6457 8413 26", "bilgi@ornek.com.tr"]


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
