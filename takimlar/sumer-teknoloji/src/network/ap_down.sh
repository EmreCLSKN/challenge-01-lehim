#!/bin/bash
# Removes the Wi-Fi access point completely (eth0 untouched). On the board: sudo bash ap_down.sh
nmcli con down wireguardia-ap 2>/dev/null
nmcli con delete wireguardia-ap 2>/dev/null && echo "[+] wireguardia-ap removed" || echo "[i] wireguardia-ap does not exist"
rm -f /etc/NetworkManager/dispatcher.d/90-wireguardia-ap
sysctl -qw net.ipv4.conf.all.send_redirects=1
ip -4 -br addr show eth0; ip route show default
