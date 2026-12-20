# src/

Application and inference code running on the board (Python standard library + numpy/onnxruntime from the reference image).

| File | Purpose |
|---|---|
| `capture.py` | Live packet capture via `AF_PACKET` raw socket (first 128 bytes, headers only) or pcap replay |
| `pcapstream.py` | pcap reading/writing and Ethernet/IPv4/TCP/UDP/ICMP/ARP header parsing |
| `features.py` | 23 features per source IP in 1-second windows (also used during training) |
| `detector.py` | Last 10 windows per IP → preprocessing (CPU) → 1D CNN (TIDL / C7x-MMA, or CPU fallback) |
| `rules.py` | Rule-based fallback activated if model files are missing |
| `server.py` | Live monitoring panel: HTTP server, per-second SSE updates, labeled recording API |
| `auth.py` | Panel login: cookie session (HttpOnly, SameSite=Strict, 12 h), 5-min lockout after 5 failed attempts |
| `web/` | Panel UI: `login.html`, `index.html` (overview, alerts, devices, live packets, recording, system), `css/`, `js/`, `img/`. No external libraries or CDN, works offline; inline scripts blocked by CSP |
| `thermal.py` | Board temperature sensors and fan |
| `evaluate.py` | Evaluates on `test-set/`, produces `results.json` and `predictions.csv` |
| `network/ap_up.sh`, `network/ap_down.sh` | Sets up / tears down the board as a Wi-Fi AP so client traffic routes through it for monitoring |

Live execution (on the board):

```bash
sudo python3 src/server.py --iface wlan0 --model model            # http://127.0.0.1:8080
sudo python3 src/server.py --iface wlan0 --model model --cpu      # comparison: CPU only
python3 src/server.py --pcap test-set/samples/syn_flood_001.pcap --loop --model model   # from recording
```
