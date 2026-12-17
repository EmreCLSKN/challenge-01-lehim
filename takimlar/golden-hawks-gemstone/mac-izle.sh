#!/usr/bin/env bash
# MAC'TE çalışır. Paketi karta gönderir, modeli kartta başlatır ve çıktıyı
# Mac'in tarayıcısında http://localhost:8000 adresinde açar.
#
#   bash mac-izle.sh                 sadece canlı izle
#   bash mac-izle.sh --kaydet        canlı izle + kutulu videoyu kaydet
#   bash mac-izle.sh --esik 0.3      diğer seçenekler kartta calistir.sh'ye aynen gider
#
# Durdurmak: bu terminalde Ctrl+C (bir kez). Kayıtlar otomatik olarak Mac'e,
# bu klasördeki kayitlar-karttan/ altına indirilir.
set -uo pipefail

KART="${KART:-gemstone@192.168.7.2}"
PORT="${PORT:-8000}"
KLASOR="$(cd "$(dirname "$0")" && pwd)"
AD="$(basename "$KLASOR")"
SOKET="/tmp/gemstone-ssh-$$"
SSH=(ssh -o ControlMaster=auto -o ControlPath="$SOKET" -o ControlPersist=120 -o ConnectTimeout=5)

kapat() { ssh -o ControlPath="$SOKET" -O exit "$KART" > /dev/null 2>&1 || true; }
trap kapat EXIT

echo ">>> Karta bağlanılıyor ($KART). Şifre bir kez sorulacak."
if ! "${SSH[@]}" "$KART" true; then
  echo ">>> Karta bağlanılamadı. USB-C kablosunu ve kartın açık olduğunu kontrol edin (ping 192.168.7.2)."
  exit 1
fi

echo ">>> Paket karta gönderiliyor..."
COPYFILE_DISABLE=1 tar -czf - -C "$(dirname "$KLASOR")" --exclude "$AD/kayitlar-karttan" --exclude "$AD/kayitlar" \
  --exclude "$AD/test-seti" --exclude "$AD/cikti" "$AD" \
  | "${SSH[@]}" "$KART" "rm -rf ~/deprem-canli.yeni && mkdir -p ~/deprem-canli.yeni && tar -xzf - -C ~/deprem-canli.yeni \
      && mkdir -p ~/deprem-canli && cp -r ~/deprem-canli.yeni/'$AD'/. ~/deprem-canli/ && rm -rf ~/deprem-canli.yeni \
      && chmod +x ~/deprem-canli/calistir.sh"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN > /dev/null 2>&1; then
  echo ">>> Mac'te $PORT portu dolu (eski bir bağlantı açık kalmış olabilir). Kapatıp tekrar deneyin"
  echo "    ya da başka port kullanın: PORT=8001 bash mac-izle.sh"
  exit 1
fi

echo ">>> Model kartta başlatılıyor. Tarayıcı: http://localhost:$PORT"
echo ">>> Kartın sudo şifresi sorulursa girin. Durdurmak için: Ctrl+C (bir kez)"
( sleep 15; open "http://localhost:$PORT" ) &
# -L: kartın 8000 portunu Mac'in localhost:$PORT adresine bağlar. -t: Ctrl+C karttaki programa gider.
"${SSH[@]}" -t -o ExitOnForwardFailure=yes -L "$PORT:localhost:8000" "$KART" \
  "cd ~/deprem-canli && sudo ./calistir.sh $*"

echo ">>> Kayıtlar Mac'e indiriliyor..."
mkdir -p "$KLASOR/kayitlar-karttan"
if "${SSH[@]}" "$KART" "ls ~/deprem-canli/kayitlar/ 2>/dev/null | grep -qE '(\.(mp4|avi)|^ham-.*)\$'"; then
  scp -r -o ControlPath="$SOKET" -q "$KART:deprem-canli/kayitlar/*" "$KLASOR/kayitlar-karttan/" \
    && echo ">>> Kayıtlar: $KLASOR/kayitlar-karttan/" && open "$KLASOR/kayitlar-karttan/"
else
  echo ">>> Kartta kayıt yok (kaydetmek için: bash mac-izle.sh --kaydet)."
fi
