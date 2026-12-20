# net: ethernet: ti: am65-cpsw-nuss: Fix skb size by accounting for skb_shared_info

Backport of upstream commit 02c4d6c26f1f ("net: ethernet: ti: am65-cpsw-nuss: Fix skb size by
accounting for skb_shared_info"), CVE-2025-38545, onto `v6.12.24-ti-arm64-r43-t3-gem-o1`.
The author is unchanged (Chintan Vankar, TI). The diff is the same as upstream; only line offsets differ.

## Problem

`am65_cpsw_build_skb()` builds the RX skb with `AM65_CPSW_MAX_PACKET_SIZE` (2024) + headroom as
the buffer size. That leaves no room for `skb_shared_info`, so the usable data area is about
1704 bytes. The port accepts frames up to 2024 bytes (`RX_MAXLEN`). Any received frame of
1705–2024 bytes therefore hits `skb_put()` past the end:

```
skbuff: skb_over_panic: text:... len:1901 put:1901 head:... data:... tail:0x86d end:0x7a8 dev:eth0
kernel BUG at net/core/skbuff.c:209!
Internal error: Oops - BUG: 00000000f2000800 [#1] PREEMPT_RT SMP
CPU: 0 UID: 0 PID: 130 Comm: irq/251-8000000 Tainted: G           O       6.12.24-ti #1
Call trace:
 skb_panic+0x58/0x68
 skb_put+0x74/0x80
 am65_cpsw_nuss_rx_packets+0x2ac/0x5e0
 am65_cpsw_nuss_rx_poll+0x80/0x180
 __napi_poll.constprop.0+0x40/0x208
 net_rx_action+0x350/0x3d0
 ...
Kernel panic - not syncing: Oops - BUG: Fatal exception in interrupt
```

On a T3-GEM-O1 this shows up as **random reboots** that leave nothing in the journal. The panic
stops the other CPUs before anything is written to disk, so the board just resets after
`kernel.panic` seconds. It depends only on the traffic on the wired LAN, not on what the board is
doing. On our network, a device that sends ~1900-byte IPv4 frames reset the board anywhere from
1.5 minutes to an hour after boot. We captured the trace above with ramoops.

## Fix

Pass `PAGE_SIZE` as the skb length (upstream v3, as suggested by Jakub Kicinski). 2024 bytes +
headroom + `skb_shared_info` fits in one page.

## Testing (T3-GEM-O1, Ubuntu 22.04 image, 6.12.24-ti PREEMPT_RT)

- Kernel built from this branch with the board's `/proc/config.gz`, using GCC 13.3 / binutils 2.42.
  The config is identical to the shipped one, and the resulting `Image` is the same size as the
  shipped one.
- Before: two `skb_over_panic` resets in a row, at 91 s and 190 s after boot, both on 1901-byte frames.
- After: with `RX_MAXLEN` left at the default 2024, a 1897-byte IPv4 frame was received normally.
  No BUG or panic, and the board kept running.
- Interim workaround for users on the shipped kernel: write 1536 to port 1 `RX_MAXLEN`
  (`0x08022024`). The hardware then drops oversized frames before they reach the driver.

Upstream:
- https://patchew.org/linux/20250707085201.1898818-1-c-vankar@ti.com
- https://osv.dev/vulnerability/CVE-2025-38545
