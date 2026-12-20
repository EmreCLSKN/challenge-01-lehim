"""Rule-based fallback detector, used only when the model files cannot be loaded.

classify(features) -> (class_id, confidence); class "normal" never raises an alert.
Class ids are the same as the model's (normal, port_scan, syn_flood, udp_flood, icmp_flood, brute_force).
"""

THRESHOLDS = {
    "port_scan_ports": 30,      # distinct destination ports per second
    "syn_flood_syn": 200,       # SYNs per second
    "syn_flood_ratio": 0.8,
    "udp_flood_pkts": 500,
    "icmp_flood_pkts": 200,
    "brute_conn": 5,            # new connections to the same port per second
}


def classify(f: dict) -> tuple[str, float]:
    t = THRESHOLDS
    # Port scan first: a fast scan also produces many SYNs, but they go to many different ports
    if f["uniq_dst_ports"] >= t["port_scan_ports"]:
        return "port_scan", min(1.0, f["uniq_dst_ports"] / (2 * t["port_scan_ports"]))
    if f["syn"] >= t["syn_flood_syn"] and f["syn_ratio"] >= t["syn_flood_ratio"]:
        return "syn_flood", min(1.0, f["syn"] / (2 * t["syn_flood_syn"]))
    if f["udp_ratio"] > 0.9 and f["pkts"] >= t["udp_flood_pkts"]:
        return "udp_flood", min(1.0, f["pkts"] / (2 * t["udp_flood_pkts"]))
    if f["icmp_ratio"] > 0.9 and f["pkts"] >= t["icmp_flood_pkts"]:
        return "icmp_flood", min(1.0, f["pkts"] / (2 * t["icmp_flood_pkts"]))
    if f["max_syn_same_dport"] >= t["brute_conn"]:
        return "brute_force", min(1.0, f["max_syn_same_dport"] / (2 * t["brute_conn"]))
    return "normal", 1.0
