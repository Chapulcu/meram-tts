#!/bin/bash
# Var olan bir sesi ek cümlelerle (deneyler/veri/ek_cumleler.tsv) yeniden eğitir. Eski model değişmez; yenisi
# deneyler/akustik/agirliklar/ema_<ses>_v2.pt olarak ayrı yazılır. Çözücü aynı kalır.
#
# Kullanım (proje klasöründe):
#   nohup caffeinate -is bash sesler/ek_egitim.sh kadin > deneyler/veri/kadin_ek_hat.log 2>&1 &
# Kısa deneme:  EK=_deneme ADET=20 ADIM=40 bash sesler/ek_egitim.sh kadin
# Üretim ve denetim kaldığı yerden sürer. Mac pildeyken doluluk %25'in altına inerse şarja takılana dek bekler.
set -u
cd "$(dirname "$0")/.."
SES=$1
EK=${EK:-_v2}
ADET=${ADET:-900}
ADIM=${ADIM:-20000}
TEKRAR=${TEKRAR:-3}            # ek cümleler eğitimde kaç kat sık görülsün
AD=$SES$EK
KOK=$PWD
VERI=deneyler/veri/${AD}_ek
KARMA=deneyler/akustik/veri_$AD
export HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONWARNINGS=ignore
adim() { echo "$(date '+%F %H:%M:%S') $*"; }
dur() { adim "HATA: $1 (ayrıntı: $2)"; tail -5 "$2"; exit 1; }
pil() {
  local soylendi=
  while pmset -g batt | grep -q "Battery Power" && [ "$(pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d %)" -lt 25 ]; do
    [ -z "$soylendi" ] && adim "PİL AZ: şarja takılması bekleniyor" && soylendi=1
    sleep 30
  done
}
mkdir -p "$VERI"
[ -f deneyler/veri/ek_cumleler.tsv ] || (cd deneyler && .venv/bin/python veri/ek_cumleler.py)

adim "1/4 veri üretimi ($ADET cümle)"
for ((b = 0; b < ADET; b += 150)); do
  pil
  n=$((ADET - b < 150 ? ADET - b : 150))
  (cd sesler && .venv/bin/python uret_voxcpm.py --ses "$SES" --klasor "${AD}_ek" --cumleler ../deneyler/veri/ek_cumleler.tsv \
    --baslangic "$b" --adet "$n") >> "$VERI/uretim.log" 2>&1 || dur "veri üretimi" "$VERI/uretim.log"
  adim "   $((b + n))/$ADET"
done

pil; adim "2/4 Whisper denetimi"
(cd deneyler && .venv/bin/python veri/denetle.py --veri "veri/${AD}_ek" --cumleler veri/ek_cumleler.tsv --okunus-kurallari) \
  > "$VERI/denetim.log" 2>&1 || dur "denetim" "$VERI/denetim.log"
grep -E "geçen|oranı" "$VERI/denetim.log" | sed 's/^/   /'

pil; adim "3/4 hizalama ve latentler"
rm -rf "$VERI/hazir"
(cd deneyler && .venv/bin/python akustik/veri_hazirla.py --veri "veri/${AD}_ek" --cumleler veri/ek_cumleler.tsv \
  --cikti "veri/${AD}_ek/hazir" --okunus-kurallari) > "$VERI/hazirla.log" 2>&1 || dur "hazırlama" "$VERI/hazirla.log"
adim "   $(grep / "$VERI/hazirla.log" | tail -1)"
# Karma eğitim klasörü: sesin ilk verisi + ek veri (TEKRAR kat); yalnızca bağlantı, kopya yok
mkdir -p "$KARMA"; find "$KARMA" -type l -name 'parca_*.pt' -delete
for p in "deneyler/akustik/veri_$SES"/parca_*.pt; do ln -s "$KOK/$p" "$KARMA/$(basename "$p")"; done
for ((t = 1; t <= TEKRAR; t++)); do
  for p in "$VERI/hazir"/parca_*.pt; do ln -s "$KOK/$p" "$KARMA/parca_ek${t}_$(basename "$p" | tr -dc 0-9).pt"; done
done

pil; adim "4/4 akustik model eğitimi ($ADIM adım)"
(cd deneyler && .venv/bin/python akustik/egit.py --veri "akustik/veri_$AD" --adim "$ADIM" --olcum-araligi 2000 \
  --dogrulama 50 --ad "$AD" --cozucu "agirliklar/decoder_$SES.pt") > "$VERI/egitim.log" 2>&1 || dur "eğitim" "$VERI/egitim.log"
grep -E "eğitim:|ÖNCE|SONRA" "$VERI/egitim.log" | sed 's/^/   /'
adim "TAMAMLANDI: deneyler/akustik/agirliklar/ema_$AD.pt"
