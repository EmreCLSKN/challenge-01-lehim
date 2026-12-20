"""pylock.toml -> 'url sha256 dosya_adi' satirlari (Linux x86_64, Python 3.10), kucukten buyuge."""
import re, sys, urllib.parse as u
L = []
for p in open(sys.argv[1]).read().split('[[packages]]')[1:]:
    ad = re.search(r'name = "([^"]+)"', p)[1]; c = []
    for url in re.findall(r'url = "([^"]+\.whl)[^"]*"', p):
        n = u.unquote(url.rsplit('/', 1)[1]); son = p[p.index(url):]
        if re.search(r'win|macos|aarch64|musl|i686|ppc|s390|armv7', n) or not re.search(r'cp310-cp310|py3-none|py2\.py3|abi3', n): continue
        h = re.search(r'sha256 = "(\w+)"', son); z = re.search(r'size = (\d+)', son.split('\n')[0]); c.append((int(z[1]) if z else 0, url, h[1] if h else '-', n))
    if not c: sys.exit('uygun tekerlek yok: ' + ad)
    L.append(c[0])
for _, a, b, n in sorted(L): print(a, b, n)
print(len(L), 'paket,', sum(x[0] for x in L) // 10**6, 'MB (bilinen)', file=sys.stderr)
