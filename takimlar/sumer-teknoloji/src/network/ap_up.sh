#!/bin/bash
# Turns the T3-GEM-O1 into a Wi-Fi access point (AP); clients reach the internet through eth0 via NAT.
# The eth0 connection is NEVER touched. Run on the board as root:
#   sudo bash ap_up.sh <ap_env_file>     (file contains AP_SSID=..., AP_PASSWORD=...)
#
# Safety: if the eth0 address/default route changes after bring-up, the AP is shut down immediately.
# If /run/wireguardia_ap_ok is not created within 90 s (e.g. SSH was lost), the AP shuts itself down.
set -euo pipefail

CON=wireguardia-ap
IFACE=wlan0
NET=10.42.0.1/24
ENV_FILE=${1:?ap env file required}
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${AP_SSID:?}" "${AP_PASSWORD:?}"

eth_state() { ip -4 -br addr show eth0 | awk '{print $3}'; ip route show default; }
BEFORE=$(eth_state)
echo "[i] eth0 before: $(echo "$BEFORE" | tr '\n' ' ')"

# NOTE: client isolation + proxy-ARP (forcing client-to-client traffic through the board) caused a soft
# lockup in this board's rtw88 SDIO driver on the PREEMPT_RT kernel, so it stays disabled.
# The built-in Wi-Fi also needs the rtw88 beacon fix installed first (board/build_rtw88.sh, see README.md).
rm -f /etc/NetworkManager/dispatcher.d/90-wireguardia-ap

nmcli con delete "$CON" >/dev/null 2>&1 || true
# starts with autoconnect off; switched on below once the 90 s confirmation arrives
nmcli con add type wifi ifname "$IFACE" con-name "$CON" autoconnect no ssid "$AP_SSID" \
    802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
    802-11-wireless.ap-isolation false 802-11-wireless.powersave 2 \
    ipv4.method shared ipv4.addresses "$NET" ipv4.never-default yes \
    ipv6.method disabled \
    wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp \
    wifi-sec.pmf disable wifi-sec.psk "$AP_PASSWORD" >/dev/null
echo "[+] connection '$CON' created"

# Rollback timer
rm -f /run/wireguardia_ap_ok
# on confirmation, start on boot is enabled (the eth0 crash was fixed by the am65-cpsw patch)
setsid -f bash -c "sleep 90; if [ -e /run/wireguardia_ap_ok ]; then nmcli con mod $CON connection.autoconnect yes; logger 'wireguardia-ap: confirmed, autoconnect on boot'; else nmcli con down $CON; logger 'wireguardia-ap: no confirmation, AP shut down'; fi" \
    >/dev/null 2>&1 < /dev/null

nmcli --wait 30 con up "$CON" >/dev/null
sleep 2

AFTER=$(eth_state)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "[!] eth0 state changed, shutting the AP down!"
    echo "    after: $(echo "$AFTER" | tr '\n' ' ')"
    nmcli con down "$CON" || true
    exit 1
fi
echo "[+] eth0 unchanged: $(echo "$AFTER" | tr '\n' ' ')"
echo "[+] AP up: $(ip -4 -br addr show $IFACE)"
echo "[i] ip_forward=$(sysctl -n net.ipv4.ip_forward)"
echo "[i] NAT: $(iptables -t nat -S | grep -c MASQUERADE) MASQUERADE rule(s)"
echo "[i] waiting 90 s for confirmation (/run/wireguardia_ap_ok)"
