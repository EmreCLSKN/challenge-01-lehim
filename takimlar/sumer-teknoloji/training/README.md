# training/

Data generation runs on the board (isolated lab); training and TIDL compilation run on a PC.

| Script | Where | Purpose |
|---|---|---|
| `lab_generate.sh` | board (root) | Connects two network namespaces (`t3lab-attacker` 10.99.0.2 ↔ `t3lab-victim` 10.99.0.1) via a single veth pair with no default route so traffic cannot escape. Each round records 18 captures: 3x normal; 7x port_scan (SYN, connect, UDP, FIN/NULL/XMAS/ACK, slow -T2, horizontal, ARP discovery); SYN and UDP floods to open/closed ports; 2x ICMP flood; 2x brute_force. Each saved as `<timestamp>__<class>.pcap` |
| `lab_capture.py` | board | 128-byte header capture on the victim interface (both directions, including victim replies) |
| `real_capture.py` | board (root) | Real "normal" traffic: only the board's own IP (team browser traffic routed via SOCKS proxy); excludes VPN tunnels, SSH, panel, and other AP client flows |
| `lab_normal.py` | board | Normal user profiles: browsing, DNS, ping, large downloads, video-stream-like UDP |
| `lab_services.py` | board | HTTP, mock SSH banner, DNS-like UDP, streaming, and download services on the victim |
| `lab_bruteforce.py` | board | High-rate short sessions to the same service (password-guessing pattern; no real credentials) |
| `dataset.py` | PC | pcap → 1 s window → per-IP features → 10-window sequences (`X[N,10,23]`); victim/server sequences in lab captures are labeled `normal` |
| `train.py` | PC (GPU) | 1D CNN training, recording-based (by file) train/val split, ONNX export (`ids_cnn.onnx` + `preprocessing.json`) |
| `tidl_compile.py`, `tidl_compile.sh` | PC (Docker) | 8-bit quantization and TIDL compilation with `edgeai-tidl-tools` 11_00_06_00 |
| `build_test_set.py` | PC | Builds 10-second, payload-stripped, IP-anonymized test samples (`samples/`, `labels.csv`, `classes.txt`) from held-out captures |

Class labels: `normal`, `port_scan`, `syn_flood`, `udp_flood`, `icmp_flood`, `brute_force`.

PC environment: Ubuntu 24.04 (WSL2), Python 3.12, torch 2.14 (CUDA), scikit-learn 1.10, onnx 1.23.
TIDL compilation: Ubuntu 22.04 + `edgeai-tidl-tools` in Docker (Python 3.10, `onnxruntime-tidl` 1.15); the repo is mounted at `/workspace` inside the container.

```bash
# on the board, labeled data via isolated lab (≈ 10 min per round)
sudo bash training/lab_generate.sh ~/data/train 4
sudo bash training/lab_generate.sh ~/data/test 2           # separate session: test-set source
# (optional) real traffic from your own device, 5-min capture
sudo python3 training/real_capture.py eth0 ~/data/real/$(date +%Y%m%d_%H%M%S)__normal.pcap 300 <panel_port>
# on PC
python training/dataset.py data/train --output data.npz
python training/train.py data.npz --output model --epochs 60
bash training/tidl_compile.sh data.npz                     # -> model/tidl_artifacts/
python training/build_test_set.py data/test test-set --duration 10 --per-class 8 --cap normal=32 port_scan=16
```
