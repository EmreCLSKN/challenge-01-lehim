#!/bin/bash
# Generates labelled attack/normal traffic, in a FULLY ISOLATED on-board lab.
#
# Two network namespaces are created and connected only by a veth pair:
#     ng-attacker (10.99.0.2)  <== veth ==>  ng-victim (10.99.0.1)
# Neither has a default route: the generated traffic CANNOT leave these two ends (to the board's own network,
# Wi-Fi or the internet). Attacks target only the victim namespace we create ourselves.
# Only standard network test tools are used (nmap, hping3); no exploits.
#
#   sudo bash lab_generate.sh <output_dir> [repetitions]
# Output: <output>/<time>__<class>.pcap  (class in the file name = label of the attacker 10.99.0.2's traffic)
set -euo pipefail
mkdir -p "${1:?output directory}"
OUT=$(readlink -f "$1"); REPS=${2:-3}
HERE=$(dirname "$(readlink -f "$0")")
A=ng-attacker; V=ng-victim
command -v nmap >/dev/null && command -v hping3 >/dev/null || { echo "nmap and hping3 are required"; exit 1; }

cleanup() {
    ip netns pids $A 2>/dev/null | xargs -r kill 2>/dev/null || true
    ip netns pids $V 2>/dev/null | xargs -r kill 2>/dev/null || true
    ip netns del $A 2>/dev/null || true
    ip netns del $V 2>/dev/null || true
}
trap cleanup EXIT
cleanup
ip netns add $A; ip netns add $V
ip link add ng-att type veth peer name ng-vic
ip link set ng-att netns $A; ip link set ng-vic netns $V
ip -n $A addr add 10.99.0.2/24 dev ng-att; ip -n $V addr add 10.99.0.1/24 dev ng-vic
# extra "servers" on the victim side (10.99.0.10-40): for multi-target normal traffic and horizontal scans
for i in $(seq 10 40); do ip -n $V addr add 10.99.0.$i/24 dev ng-vic; done
TARGETS=10.99.0.1,10.99.0.10-40
for n in $A $V; do ip -n $n link set lo up; done
ip -n $A link set ng-att up; ip -n $V link set ng-vic up
ip netns exec $V sysctl -qw net.ipv4.tcp_syncookies=1 net.ipv4.icmp_ratelimit=0

# Services on the victim: HTTP (80), SSH-like greeting TCP (22), DNS-like UDP (53)
ip netns exec $V python3 -m http.server 80 --bind 0.0.0.0 >/dev/null 2>&1 &
ip netns exec $V python3 "$HERE/lab_services.py" >/dev/null 2>&1 &
sleep 1

record() {   # record <class> <seconds> <command...>   : runs the command while capturing on the victim interface
    local cls=$1 secs=$2; shift 2
    local f="$OUT/$(date +%Y%m%d_%H%M%S)__${cls}.pcap"
    ip netns exec $V python3 "$HERE/lab_capture.py" ng-vic "$f" "$secs" &
    local cp=$!; sleep 0.5
    timeout -k 3 --signal=INT "$secs" ip netns exec $A "$@" >/dev/null 2>&1 || true
    wait $cp || true
    echo "$(date +%T) $cls $(stat -c %s "$f") bytes"
}
rnd() { echo $(( $1 + RANDOM % ($2 - $1 + 1) )); }

for r in $(seq "$REPS"); do
    # normal: browsing/video/download/DNS profiles at human pace (server replies are recorded too)
    record normal 40 python3 "$HERE/lab_normal.py" $TARGETS
    record normal 40 python3 "$HERE/lab_normal.py" $TARGETS
    record normal 40 python3 "$HERE/lab_normal.py" $TARGETS
    # port scans with different techniques and rates
    # (if a scan finishes early it repeats at different rates for the whole recording; slow/stealth scans included)
    record port_scan 30 bash -c "while :; do nmap -n -Pn -sS --max-rate $(rnd 20 3000) -p 1-$(rnd 1000 65535) 10.99.0.1; sleep 0.\$((RANDOM % 9)); done"
    record port_scan 30 bash -c "while :; do nmap -n -Pn -sT --max-rate $(rnd 20 1500) --top-ports $(rnd 100 2000) 10.99.0.1; done"
    record port_scan 30 bash -c "while :; do nmap -n -Pn -sU -T4 --max-rate $(rnd 20 500) --top-ports $(rnd 50 300) 10.99.0.1; done"
    # flag scans (FIN / NULL / XMAS / ACK), in turn within one recording
    record port_scan 30 bash -c "while :; do for t in -sF -sN -sX -sA; do nmap -n -Pn \$t --max-rate $(rnd 50 2000) --top-ports $(rnd 200 1500) 10.99.0.1; done; done"
    # slow scan (-T2: one port every ~0.4 s)
    record port_scan 40 nmap -n -Pn -sS -T2 -p 1-$(rnd 200 2000) 10.99.0.1
    # horizontal scan: a few common ports on many addresses of the subnet
    record port_scan 30 bash -c "while :; do nmap -n -Pn -sS --max-rate $(rnd 20 2000) -p 22,80,443,445,3389,8080 10.99.0.1-40; done"
    # live host discovery (on a local network nmap asks via ARP)
    record port_scan 30 bash -c "while :; do nmap -n -sn 10.99.0.1-$(rnd 40 254); sleep 0.\$((RANDOM % 9)); done"
    # SYN flood: to an open port (SYN-ACK comes back) and to a closed port (RST comes back)
    record syn_flood 30 hping3 -S -p 80 -i u$(rnd 100 2000) 10.99.0.1
    record syn_flood 30 hping3 -S -p $(rnd 1000 60000) -i u$(rnd 100 2000) 10.99.0.1
    # UDP flood: to an open service (replies) and to a closed port (ICMP "unreachable" comes back)
    record udp_flood 30 hping3 --udp -p 53 -d $(rnd 64 1200) -i u$(rnd 100 2000) 10.99.0.1
    record udp_flood 30 hping3 --udp -p $(rnd 1000 60000) -d $(rnd 64 1200) -i u$(rnd 100 2000) 10.99.0.1
    # ICMP flood (the victim sends echo replies)
    record icmp_flood 30 hping3 --icmp -d $(rnd 56 1000) -i u$(rnd 100 2000) 10.99.0.1
    record icmp_flood 30 hping3 --icmp -d $(rnd 56 1400) -i u$(rnd 300 5000) 10.99.0.1
    # brute force: many short sessions to the same service (password-guessing pattern)
    record brute_force 40 python3 "$HERE/lab_bruteforce.py" 10.99.0.1 22 "$(rnd 5 40)"
    record brute_force 40 python3 "$HERE/lab_bruteforce.py" 10.99.0.1 22 "$(rnd 3 15)"
done
echo "done: $OUT"
