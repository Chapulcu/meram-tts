"""Metni seslendirmeden önce okunuşa hazırlayan ön düzeltme; normalizer-tr'den önce çalışır.

normalizer-tr sayıları, tarihleri, tutarları ve IBAN'ı iyi okur; çözemediği yazımları ise harfiyen söyler:
"12/B" -> "bir iki eğik çizgi be", "M'si" -> "me kesme se i". Buradaki kurallar yalnızca bu tür yazımlara
dokunur, düz cümleler olduğu gibi geçer:

    adres        No:12/B D:7            numara oniki be daire yedi ("be" uzatılır)
    kesir        3/4'ü, 7/24            dörtte üçü, yedi yirmi dört
    eğik çizgi   Bornova/İzmir          Bornova, İzmir
    ekler        15inde, 1990'lı, SMS'le, D'nin bin dokuz yüz doksanlı, es em esle, denin
    telefon      0532 123 45 67         sıfır beşyüzotuz iki, yüzyirmi üç, kırk beş, altmış yedi
    kart, TC     4543 1234 5678 9010    dört beş dört üç, bir iki üç dört, …
    blok         B Blok, Blok C         beee Blok, Blok ceee (uzatılır)
    sıra sayısı  5. sınıf, 3 katta      beşinci sınıf, üçüncü katta
    Roma rakamı  XIX. yüzyıl            on dokuzuncu yüzyıl
    kayıt no     2026/10/4581           iki bin yirmi altı, on, dört bin …
    plaka, kod   35 ABC 123, TK 2412    otuz beş a be ce yüz yirmi üç, te ka iki bin …
"""
import re

from normalizer_tr import Normalizer

_normalizer = Normalizer()
HARF = {"a": "a", "b": "be", "c": "ce", "ç": "çe", "d": "de", "e": "e", "f": "fe", "g": "ge", "ğ": "yumuşak ge",
        "h": "he", "ı": "ı", "i": "i", "j": "je", "k": "ke", "l": "le", "m": "me", "n": "ne", "o": "o", "ö": "ö",
        "p": "pe", "r": "re", "s": "se", "ş": "şe", "t": "te", "u": "u", "ü": "ü", "v": "ve", "y": "ye", "z": "ze",
        "q": "kü", "w": "ve", "x": "iks"}
RAKAM = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
ONLAR = "on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan"
# Sayıdan sonra tek başına kalan harf (12/B) seste yutuluyor: model onu bir hece gibi 160 ms'de geçiyor. Son ünlüsü üçe
# katlanarak işaretlenir ("beee"); ornekle.py işareti kaldırır ve heceyi uzatır.
ISARET = re.compile(r"(?<!\w)([^\W\d_]?([aeıioöuü]))\2\2(?!\w)")
IYELIK = {"bir": "biri", "iki": "ikisi", "üç": "üçü", "dört": "dördü", "beş": "beşi", "altı": "altısı",
          "yedi": "yedisi", "sekiz": "sekizi", "dokuz": "dokuzu"}
BUYUK = "A-ZÇĞİÖŞÜ"
KUCUK = "a-zçğıöşü"
UNLU = set("AEIİOÖUÜ")
KESME = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "´": "'", "`": "'"})
EK = rf"(?:'([{KUCUK}]+))?"
# Harflerinin Türkçe adıyla değil yerleşmiş okunuşuyla bilinen kısaltmalar
YERLESIK = {"SMS": "es em es", "TBMM": "tebe meme"}     # "te be me me" yazılınca baştaki "te" yutuluyor
# Adres kısaltmaları yalnızca bir addan ya da sokak numarasından sonra açılır ("Atatürk Cad.", "1734 Sok.")
ADRES = {"mah": "Mahallesi", "cad": "Caddesi", "cd": "Caddesi", "sok": "Sokak", "sk": "Sokak", "blv": "Bulvarı",
         "bulv": "Bulvarı", "apt": "Apartmanı"}


ROMA = {"I": 1, "V": 5, "X": 10}
SIRA = {"bir": "birinci", "iki": "ikinci", "üç": "üçüncü", "dört": "dördüncü", "beş": "beşinci", "altı": "altıncı",
        "yedi": "yedinci", "sekiz": "sekizinci", "dokuz": "dokuzuncu", "on": "onuncu", "yirmi": "yirminci",
        "otuz": "otuzuncu", "kırk": "kırkıncı", "elli": "ellinci", "altmış": "altmışıncı", "yetmiş": "yetmişinci",
        "seksen": "sekseninci", "doksan": "doksanıncı", "yüz": "yüzüncü", "bin": "bininci"}
# "5." büyük harften önce cümle sonu da olabilir: yalnızca bu adlardan önce sıra sayısıdır ("1734. Sokak", "4. Murat")
SIRA_ARDI = r"(?:cadde|sokak|sokağ|köprü|levent|noter|asliye|ağır ceza|sulh|icra|hukuk|lig|uluslararası|ulusal|geleneksel|olağan)"
# Noktasız "5 kata bıraktık" da kattır; "5 kata çıktı" (beş misli), "3 kata kadar", "toplam 4 katta" sayı olarak kalır
KAT_SAYISI = r"(?<!toplam )(?<!yaklaşık )(?<!en az )(?<!en fazla )(?<!ortalama )(?<!her )(?<!tam )(?<!ilk )(?<!son )"
KAT = (r"kat(?:ta(?:ki\w*|y\w+|sın\w*)?(?!\w)|tan(?!\w)(?! (?:fazla|az|çok|yüksek|alçak|oluş|ibaret|büyük|uzun))|"
       r"a(?!\w)(?! (?:kadar|yakın|varan|dek|değin|çık|ulaş|art|yüksel|katla|var[ıd])))")
# Tek harfli Roma rakamı kişi adının baş harfi de olabilir ("V. Hugo"): yalnızca bu sözcüklerden önce sayı sayılır
ROMA_ARDI = (r"(?:yüzyıl|asır|bölüm|kısım|cilt|bölge|etap|dönem|kat\b|sınıf|derece|grup|ünite|madde|kolordu|ordu|dünya sava|"
             r"meşrutiyet|murat|mehmet|ahmet|mustafa|osman|selim|bayezid|abdülhamid|mahmud|mahmut|süleyman)")
# Kesme işareti unutulmuş ekler (15inde, 3ten, 90lar); ölçü birimleri (kg, m, sa) ve kapı harfi (12a) bunlara uymaz
YALIN_EK = (r"s?[ıiuü](?:n(?:[ıiuü]n?|[ae]|d[ae](?:n|ki)?|c[ıiuü]\w*))?|nc[ıiuü]\w*|[dt][ae](?:n|ki(?:ler)?)?|[yn][ae]|l[ae]r\w*|"
            r"l[ıiuü](?:k\w*|ğ\w*)?|l[ae]|[ae]r")


def _oku(metin):
    try:
        return _normalizer.normalize(metin, ambiguity_policy="fallback").normalized_text.strip()
    except Exception:
        return metin


def _kucuk(s):
    return s.replace("İ", "i").replace("I", "ı").lower()


def _harfler(s, k="ka"):
    """Harf harf okunuş. Kısaltma ve kodlarda K "ka" diye okunur (KDV, TK); tek harfte "ke"."""
    return " ".join(k if h == "k" else HARF.get(h, h) for h in _kucuk(s))


def _sayi_harfi(h, ek=None):
    """Sayının ardından gelen tek harf: 12/B -> "beee" (ISARET). Ek varsa heceye bitişir, uzatılmaz: 5G'ye -> "geye"."""
    okunus = HARF.get(_kucuk(h), h)
    return _ekle(okunus, ek) if ek else okunus + (okunus[-1] * 2 if okunus[-1] in "aeıioöuü" else "")


def _rakamlar(s):
    return " ".join(RAKAM[int(c)] for c in s)


def _sayi(s):
    """Baştaki sıfırlar tek tek, gerisi sayı olarak: "05" -> "sıfır beş", "123" -> "yüz yirmi üç"."""
    gerisi = s.lstrip("0")
    return " ".join(["sıfır"] * (len(s) - len(gerisi)) + ([_oku(gerisi)] if gerisi else []))


def _ekle(okunus, ek):
    return okunus + (ek or "")


# ---------------------------------------------------------------- kurallar

def _bitisik(s):
    """Telefonda "beş yüz otuz iki" -> "beşyüzotuz iki": art arda gelen kısa sayılarda model bir sözcüğü yutuyordu."""
    s = re.sub(r"\b(\w+) yüz\b", r"\1yüz", s)
    s = re.sub(rf"\b(\w*yüz) ({ONLAR})\b", r"\1\2", s)
    return re.sub(rf"\b(on (?:{'|'.join(RAKAM[1:])})),", r"\1", s)     # "on dört, yirmi altı": virgülden önceki "dört" yutuluyordu


def _harf_onu(s):
    """12/B: "on iki beee" -> "oniki beee": ayrı yazılınca model "iki"yi yineliyor ("on iki iki be")."""
    s = re.sub(r"(?<!\w)([^\W\d_]?([aeıioöuü]))\2\2'(?=\w)", r"\1", s)     # 12/B'de -> on iki bede (uzatılmaz)
    return re.sub(rf"\b({ONLAR}) ({'|'.join(RAKAM[1:])}) (?=[^\W\d_]?([aeıioöuü])\3\3(?!\w))", r"\1\2 ", s)


def _telefon(m):
    on, alan, uc, a, b, ek = m.groups()
    bas = ["artı doksan"] if on.startswith("+") else []
    alan_okunus = _sayi(alan) if bas else "sıfır " + _sayi(alan)
    return _ekle(_bitisik(", ".join([*bas, alan_okunus, _sayi(uc), _sayi(a), _sayi(b)])), ek)


def _telefon_kisa(m):   # 0850 222 0 333
    alan, *gruplar, ek = m.groups()
    return _ekle(_bitisik(", ".join(["sıfır " + _sayi(alan), *(_sayi(g) for g in gruplar)])), ek)


def _gruplu_rakam(m):
    s = re.sub(r"\D", "", m[1])
    boy = 4 if len(s) == 16 else 3
    return _ekle(", ".join(_rakamlar(s[i:i + boy]) for i in range(0, len(s), boy)), m[2])


def _kesir(m):
    """3/4'ü -> dörtte üçü, 1/2'si -> yarısı ("ikide biri" ve "bir bölü ikisi" seste daha sık yutuluyor)"""
    pay, payda, ek = m.groups()
    if not 0 < int(pay) < int(payda) <= 10:
        return m[0]
    bulunma = {3: "te", 4: "te", 5: "te", 6: "da", 9: "da", 10: "da"}.get(int(payda), "de")
    okunus = f"{_oku(payda)}{bulunma} "
    yarim = (int(pay), int(payda)) == (1, 2)
    pay = _oku(pay)
    if ek and (e := re.fullmatch(r"s?[ıiuü](n.*)?", ek)):   # 1/2'sini -> yarısını, 1/4'ünü -> dörtte birini
        iyelik = "yarısı" if yarim else okunus + IYELIK[pay]
        kuyruk = e[1] or ""
        for unlu in "ıiuü":     # ekin ünlüsü yazımdan değil okunuştan gelir: ünü -> ini
            kuyruk = kuyruk.replace(unlu, iyelik[-1])
        for unlu in "ae":
            kuyruk = kuyruk.replace(unlu, "a" if iyelik[-1] in "ıu" else "e")
        return iyelik + kuyruk
    return okunus + _ekle(pay, ek)


def _egik_cizgi(m):
    """Geriye kalan eğik çizgiler: "kilometre bölü saat" gibi bilinen birimleri normalizer-tr'ye bırakır."""
    sol, sag = m.groups()
    if re.search(r"\d ?$", m.string[:m.start()]) and "eğik" not in _oku("5 " + m[0]):   # 90 km/sa
        return m[0]
    if _kucuk(m[0]) == "ve/veya":
        return "ve veya"
    parcalar = []
    for p in (sol, sag):
        if p.isdigit():
            p = _sayi(p)
        elif len(p) == 1 and p.isalpha():
            p = _sayi_harfi(p) if sol.isdigit() else HARF.get(_kucuk(p), p)
        parcalar.append(p)
    return (" " if sol.isdigit() else ", ").join(parcalar)


def _numara_yolu(m):
    """2026/10/4581, 2026/145: kayıt ve dosya numarasında "eğik çizgi" denmez, bölümler virgülle ayrılır."""
    return _ekle(", ".join(_sayi(p) for p in m[1].split("/")), m[2])


def _sirali(s):
    """"21" -> yirmi birinci"""
    *bas, son = _oku(s).split()
    return " ".join([*bas, SIRA.get(son, son)])


def _roma(m):
    """XIX. yüzyıl -> on dokuzuncu yüzyıl; geçersiz dizilim (IIX) olduğu gibi kalır."""
    d = [ROMA[h] for h in m[1]]
    n = sum(-a if a < b else a for a, b in zip(d, [*d[1:], 0]))
    yazim = "X" * (n // 10) + ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][n % 10]
    return _sirali(str(n)) if yazim == m[1] else m[0]


def _web(m):
    """www.site.com.tr/kurs -> ve ve ve nokta site nokta com nokta te re slaş kurs"""
    adres = m[1].rstrip("./?=&%-")
    son = m[0][m[0].rindex(adres) + len(adres):].lstrip("/")
    parcalar = []
    for p in re.findall(r"[^\W\d_]+|\d+|[./_-]", adres):
        if p in "./_-":
            p = {".": "nokta", "/": "slaş", "_": "alt çizgi", "-": "tire"}[p]
        elif p.isdigit():
            p = _rakamlar(p)
        elif _kucuk(p) == "www":
            p = "ve ve ve"
        elif len(p) <= 3 and not UNLU & set(p.upper()):
            p = _harfler(p)
        parcalar.append(p)
    return " ".join(parcalar) + son


def _ekli(m):
    """Kesme işaretli ek normalizer-tr'de "kesme" diye okunuyorsa kökün okunuşuna bitiştirilir."""
    kok, ek = m.groups()
    if len(kok) == 1 and kok.isalpha():
        return m[0] if kok in UNLU else HARF.get(_kucuk(kok), kok) + ek
    if kok.isalpha() and not UNLU & set(kok):
        return _harfler(kok) + ek
    return _oku(kok) + ek if "kesme" in _oku(m[0]) else m[0]


KURALLAR = [
    (rf"\b((?i:{'|'.join(YERLESIK)}))\b{EK}", lambda m: _ekle(YERLESIK[m[1].upper()], m[2])),
    ("([½¼¾⅓⅔])", lambda m: {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3"}[m[1]]),
    (r"(?<![\w@.])(?:https?://)?((?:www\.)[\w-]+(?:\.[\w-]+)+(?:/[\w./?=&%-]*)?|[\w-]+(?:\.[\w-]+)*\.[a-z]{2,6}/[\w./?=&%-]*)",
     _web),
    # telefon, kart, kimlik numarası
    (rf"(?<![\d+])(\+90|0)[ -]?\(?([2-58]\d\d)\)?[ -]?(\d{{3}})[ -]?(\d\d)[ -]?(\d\d)(?!\d){EK}", _telefon),
    (rf"(?<!\d)0(\d{{3}}) (\d{{3}}) (\d) (\d{{3}})(?!\d){EK}", _telefon_kisa),
    (rf"(?<![\w.,])(?<!\d )(\d{{4}}[ -]\d{{4}}[ -]\d{{4}}[ -]\d{{4}})(?![ -]?\d){EK}", _gruplu_rakam),
    (rf"(?<![\w.,])([1-9]\d{{9,}})(?![\w]|[.,]\d){EK}", _gruplu_rakam),
    (rf"(?i:(son (?:dört|4) (?:hanesi|hane|rakamı|rakam):? ))(\d{{4}})\b", lambda m: m[1] + _rakamlar(m[2])),
    (r"(?<![\w.,/:-])(?<!\d )(0\d{2,})(?![\w/:-]|[.,]\d| \d)", lambda m: _rakamlar(m[1])),       # 00472
    # adres
    (rf"(?<=[\w)] )({'|'.join(ADRES)})\.(?=\s|,|$)", lambda m: ADRES[_kucuk(m[1])]),
    (r"\bNo ?[:.] ?(?=\d)", "numara "),
    (r"\bD(?:aire)? ?: ?(?=\d)", "daire "),
    (r"\bK(?:at)? ?: ?(?=\d)", "kat "),
    # plaka, kod
    (rf"\b(\d\d) ([{BUYUK}]{{1,3}}) (\d{{2,4}})\b", lambda m: f"{_sayi(m[1])} {_harfler(m[2])} {_sayi(m[3])}"),
    (rf"(?<![\w/.,°-])(\d{{1,3}})([{BUYUK}])(?![\w/-]){EK}",
     lambda m: f"{_sayi(m[1])} {_sayi_harfi(m[2], m[3])}"),        # 14C, 5G'ye
    (rf"(?<![\w'’.])([{BUYUK}])(?=[ -][Bb]lo[kğ])", lambda m: _sayi_harfi(m[1])),          # B Blok
    (rf"(?<=\b[Bb]lok )([{BUYUK}])(?![\w'.])", lambda m: _sayi_harfi(m[1])),               # Blok B
    (rf"(?<![\w.])([IVX]{{2,6}})\.(?= [{BUYUK}{KUCUK}])", _roma),
    (rf"(?<![\w.])([IVX])\.(?= (?i:{ROMA_ARDI}))", _roma),
    (rf"(?<![\w.,/:-])(\d+)({YALIN_EK})(?![\w/-])", r"\1'\2"),    # 15inde -> 15'inde
    # sıra sayısı: normalizer-tr "5. kat"ı "beş. kat" okuyor
    (rf"(?<![\w.,/:'-])([1-9]\d{{0,3}})\.(?= ?- ?[1-9]\d{{0,3}}\. [{KUCUK}])", lambda m: _sirali(m[1])),     # 5.-6. sınıf
    (rf"(?<![\w.,/:'])([1-9]\d{{0,3}})\.(?= [{KUCUK}])(?! (?:daire|numara|kat) \d)", lambda m: _sirali(m[1])),
    (rf"(?<![\w.,/:'-])([1-9]\d{{0,3}})\.(?= (?i:{ROMA_ARDI}|{SIRA_ARDI}))", lambda m: _sirali(m[1])),
    (rf"(?i:{KAT_SAYISI})(?<![\w.,/:'-])(?<!\d )([1-9]\d?)(?= (?i:{KAT}))", lambda m: _sirali(m[1])),
    # eğik çizgi
    (r"(?<![\w/])(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/((?:19|20)\d\d)(?![\w/])", r"\1.\2.\3"),   # gün/ay/yıl
    (r"(?<![\w/])7/24(?![\w/])", "yedi yirmi dört"),
    (rf"(?<![\w/.,-])(\d+(?:/\d+){{2,}}|(?:19|20)\d\d/\d+)(?![\w/-]|[.,]\d){EK}", _numara_yolu),
    (rf"(?<![\w/.,])(\d{{1,2}})/(\d{{1,2}})(?![\w/]|[.,]\d){EK}", _kesir),
    (r"(?<![\w/.@:-])(\w+)/(\w+)(?![\w/@]|\.\w)", _egik_cizgi),
    # ekler
    (rf"(?<![\w'.,:/@-])((?=\w*[\d{BUYUK}])[\d{BUYUK}]+(?:[.,]\d+)*)'([{KUCUK}]+)", _ekli),
    # ünlüsüz kısaltmalar okunamaz, harf harf söylenir: TK, BMW
    (rf"(?<![\w.@/'-])([{BUYUK}]{{2,5}})(?![\w@/'-]|\.\w)",
     lambda m: m[0] if UNLU & set(m[1]) or _kucuk(_oku(m[1])) != _kucuk(m[1]) else _harfler(m[1])),
]
KURALLAR = [(re.compile(desen, re.I if "mah|" in desen else 0), yeni) for desen, yeni in KURALLAR]
GEREKLI = re.compile(rf"[\d½¼¾⅓⅔]|/|'|\b(?:{'|'.join(YERLESIK)})\b|[{BUYUK}]{{2}}|www|\bblo[kğ]|(?<!\w)[IVX]\.|\b(?:{'|'.join(ADRES)})\.", re.I)


def isaretsiz(metin):
    """Uzatma işaretini kaldırır: "beee" -> "be"; işareti bilmeyen motorlar (EMA'nın kendi sesi) için."""
    return ISARET.sub(r"\1", metin)


def hazirla(metin):
    """Okunuşu belirsiz yazımları sözcüklere çevirir; metin asla kaybolmaz, hata olursa olduğu gibi döner."""
    if not GEREKLI.search(metin):
        return metin
    yeni = metin.translate(KESME)
    try:
        for desen, karsilik in KURALLAR:
            yeni = desen.sub(karsilik, yeni)
        return _harf_onu(yeni)
    except Exception:
        return metin
