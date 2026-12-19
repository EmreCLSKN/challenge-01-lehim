# dosya: 33_kurulum_gom.py — v1: C7x'in kurulum verisini ağ dosyasına gömer; parça yükleme süresi yarıya iner, sonuç bit bit aynı kalır
#
# Neden: C7x her yüklemede evrişim ağırlıklarını yeniden diziyor (büyük parçada ~50 ms). TIDL bu işin derlemede yapılmasına izin veriyor
# (partial_init_during_compile), ama TI'ın aracı büyük parçalarda iki ağırlık bloğu arasındaki 768 baytlık sabiti de siliyor ve sonuç
# bozuluyor (22,9 -> 13,3 dB). Burada aynı iş doğrulanmış dosyalar üzerinde, o ara veriler korunarak yapılır. Yeniden derleme gerekmez.
#
# Çalıştırma: önce WSL'de 32_kurulum_dok.sh, sonra  python 33_kurulum_gom.py <canli klasörü>
import glob
import os
import struct
import sys

# ==== TIDL 11_00_00_00 (AM67A) ağ dosyasındaki alanlar: itidl_ti.h'den offsetof ile okundu ====
VERSION, LAYER_SIZE, FIRST_LAYER, LAYER_COUNT, BACKUP, WEIGHT_BUFFER, TABLE_BUFFER, TABLE_ORIGINAL = 0x20250429, 1848, 176, 8, 72, 120, 152, 168
LAYER_TYPE, WEIGHT_BITS, CONV = 1584, 1832, 1
CONV_FIELDS = {"weights": 0, "inputs": 44, "outputs": 48, "groups": 52, "width": 56, "height": 60}


def embed(data, setup):
    """data: ağ dosyası, setup: kurulum verisi. Döner: (yeni dosya, açıklama)"""
    read = lambda place: struct.unpack_from("<i", data, place)[0]
    if read(0) != VERSION or read(BACKUP):
        raise SystemExit("beklenmeyen TIDL sürümü ya da kurulum verisi zaten gömülü")
    weight_size, weight_start = read(WEIGHT_BUFFER + 8), read(WEIGHT_BUFFER + 12)
    table_size, table_start = read(TABLE_BUFFER + 8), read(TABLE_BUFFER + 12)
    assert weight_start + weight_size == table_start and table_start + table_size <= len(data)
    layers, removed = [FIRST_LAYER + index * LAYER_SIZE for index in range(read(LAYER_COUNT))], []
    for place in layers:
        if read(place + LAYER_TYPE) == CONV:
            values = {name: read(place + offset) for name, offset in CONV_FIELDS.items()}
            size = values["inputs"] * values["outputs"] // values["groups"] * values["width"] * values["height"] * ((read(place + WEIGHT_BITS) + 7) // 8)
            removed.append((values["weights"], values["weights"] + size))
    removed.sort()
    assert all(first[1] <= second[0] for first, second in zip(removed, removed[1:])) and all(weight_start <= a and b <= table_start for a, b in removed)
    # Korunacak aralıklar: ağırlık bölgesinde evrişim ağırlığı olmayan her şey (sabitler, sapmalar, ölçekler, aradaki küçük bloklar)
    kept, place = [], weight_start
    for start, stop in removed:
        kept += [(place, start)] if start > place else []
        place = stop
    kept += [(place, table_start)] if table_start > place else []
    result, moves = bytearray(data[:weight_start]), []
    for start, stop in kept:
        result += b"\0" * ((start - len(result)) % 128)              # hizalama özgün dosyadakiyle aynı kalsın
        moves.append((start, stop, len(result)))
        result += data[start:stop]
    table = len(result) + (table_start - len(result)) % 128
    result += b"\0" * (table - len(result)) + data[table_start:table_start + table_size]
    result += b"\0" * (-len(result) % 64)
    backup = len(result)
    result += setup
    changed = []
    for layer in layers:                                              # yeri değişen bloklara bakan adresler
        for field in range(layer, layer + LAYER_SIZE, 4):
            value = read(field)
            for start, stop, new in moves:
                if start != new and start <= value < stop:
                    struct.pack_into("<i", result, field, value - start + new)
                    changed.append((layers.index(layer), (field - layer), value, value - start + new))
    for field, value in ((WEIGHT_BUFFER + 8, table - weight_start), (TABLE_BUFFER + 12, table), (TABLE_ORIGINAL, table), (BACKUP, backup)):
        struct.pack_into("<i", result, field, value)
    return bytes(result), f"{len(data) / 1e6:.2f} -> {len(result) / 1e6:.2f} MB, çıkan evrişim {len(removed)}, korunan {sum(b - a for a, b in kept) / 1e3:.0f} KB ({len(kept)} aralık), düzeltilen adres {changed}"


if __name__ == "__main__":
    for setup_path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "*", "kurulum.bin"))):
        folder = os.path.dirname(setup_path)
        net_path = os.path.join(folder, "subgraph_0_tidl_net.bin")
        with open(net_path, "rb") as net, open(setup_path, "rb") as setup:
            result, note = embed(net.read(), setup.read())
        with open(net_path, "wb") as net:
            net.write(result)
        os.remove(setup_path)
        print(os.path.relpath(folder, sys.argv[1]), note)
