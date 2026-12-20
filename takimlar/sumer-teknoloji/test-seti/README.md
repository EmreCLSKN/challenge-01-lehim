# test-set/

"Other" format (network traffic classification):

- `classes.txt`: 6 classes (`normal`, `port_scan`, `syn_flood`, `udp_flood`, `icmp_flood`, `brute_force`)
- `samples/<class>_<no>.pcap`: 10-second network captures (pcap, Ethernet); 80 samples
- `labels.csv`: `file,label`

Distribution: 32 `normal` (23 real user traffic, 9 lab), 16 `port_scan`, and 8 each of `syn_flood`, `udp_flood`, `icmp_flood`, and `brute_force`.

No sample was used in training. Lab samples were generated in a **separate lab session** from the training data (with different randomized rates and parameters). Real traffic samples (a team member's own browser traffic) come from separate time windows excluded from training.

Anonymization (`training/build_test_set.py`): only Ethernet + IP + TCP/UDP/ICMP/ARP headers are kept; application data (payload) is stripped. MAC addresses are fixed dummy values. Lab addresses are synthetic (`10.99.0.0/24`); all non-lab IPv4 addresses are consistently mapped into `198.18.0.0/15` (RFC 2544 benchmark range) so visited servers cannot be identified. Contains no personal data.
