#!/usr/bin/env python3
"""T3 Gemstone O1 üzerinde 288 çiftlik CPU ve TIDL ölçüm kanıtını tek komutla toplar.

Ağ, kamera, kök yetkisi veya kurulum gerektirmez. Resmî olcum/calistir.py yerine geçmez.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
TESTS_DIR = ROOT / "tests"
for _p in (SRC_DIR, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import o1_hazir  # noqa: E402
import sonuc_kontrolu  # noqa: E402
from tidl import PROVIDER  # noqa: E402

EXIT_OK = 0
EXIT_DEVICE_OR_SDK = 2
EXIT_BUNDLE = 3
EXIT_TIDL = 4
EXIT_VERIFY = 5
EXIT_OUTPUT = 6


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_output_dir(out_dir: Path, root: Path = ROOT) -> tuple[bool, Path | None, str]:
    """Çıktı yolunun proje/depo dışında, sembolik bağsız ve yeni ya da boş olduğunu doğrular."""
    raw = Path(out_dir)
    if raw.is_symlink():
        return False, None, "Çıktı yolu sembolik bağ olamaz. Proje dışında yeni ve boş bir klasör seçin."

    project_root = Path(root).resolve()
    repo_root = (
        project_root.parents[1].resolve()
        if len(project_root.parents) >= 2 and (project_root.parents[1] / "olcum").is_dir()
        else project_root
    )
    resolved = raw.resolve()

    if (
        _is_within(resolved, repo_root)
        or _is_within(repo_root, resolved)
        or _is_within(resolved, project_root)
        or _is_within(project_root, resolved)
    ):
        return False, None, "Çıktı klasörü proje veya depo dışında olmalıdır."

    if raw.exists():
        if not raw.is_dir():
            return False, None, "Çıktı yolu mevcut bir dosya olamaz."
        if any(raw.iterdir()):
            return False, None, "Çıktı klasörü boş değil. Önceki ölçümlerin üzerine yazılmaz."

    return True, resolved, "Çıktı klasörü uygun."


def check_confirmed_o1(device_kwargs: dict | None = None) -> tuple[bool, dict, str]:
    """Yalnızca marka/model teyitli gerçek T3 Gemstone O1 ve SDK ortamını kabul eder."""
    ok, info, msg = o1_hazir.check_device_evidence(**(device_kwargs or {}))
    if not ok:
        return False, info, msg
    if not info.get("kart_teyitli"):
        return (
            False,
            info,
            "Belirsiz kart modeli (SoC bulundu ancak T3 Gemstone O1 kart teyidi yok). Kesin O1 kanıtı üretilmedi.",
        )
    return True, info, msg


def check_tidl_provider() -> tuple[bool, list[str], str]:
    """Oturum açmadan TIDLExecutionProvider varlığını denetler (OpenVX tekil oturum çakışmasını önler)."""
    try:
        import onnxruntime as ort
    except ImportError:
        return False, [], "onnxruntime bulunamadı. /opt/t3-edgeai-env ortamını etkinleştirin."
    providers = list(ort.get_available_providers())
    if PROVIDER not in providers:
        return False, providers, f"{PROVIDER} bulunamadı (mevcut sağlayıcılar: {providers})."
    return True, providers, f"{PROVIDER} etkin."


def _run_evaluate_subprocess(root: Path, backend: str, target_sonuc: Path) -> tuple[bool, str]:
    cmd = [
        sys.executable,
        str(root / "src" / "evaluate.py"),
        "--test-seti",
        str(root / "test-seti"),
        "--backend",
        backend,
        "--sonuc",
        str(target_sonuc),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = err[-1] if err else f"çıkış kodu {proc.returncode}"
        return False, tail
    return True, "ok"


def _fmt_tr(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _pack_run_metrics(folder: Path, checked: dict) -> dict:
    summary = json.loads((folder / "sonuc.json").read_text(encoding="utf-8"))
    details = json.loads((folder / "ayrinti.json").read_text(encoding="utf-8"))
    ek = summary["ek_metrikler"]
    n = int(summary["ornek_sayisi"])
    exact_n = int(round(float(ek["tam_eslesme"]) * n))
    return {
        "motor": details["motor"],
        "ornek_sayisi": n,
        "hata_makro_f1": float(summary["metrik_degeri"]),
        "tam_eslesme_sayisi": exact_n,
        "tam_eslesme_orani": float(ek["tam_eslesme"]),
        "hatali_kit": int(ek["hatali_kit"]),
        "kacan_kit": int(ek["kacan_kit"]),
        "dogru_kit": int(ek["dogru_kit"]),
        "yanlis_alarm": int(ek["yanlis_alarm"]),
        "gecikme_ort_ms": float(summary["gecikme_ort_ms"]),
        "gecikme_p95_ms": float(summary["gecikme_p95_ms"]),
        "fps": float(summary["fps"]),
        "piksel_makro_f1": float(ek["piksel_makro_f1"]),
        "model_sha256": details["model_sha256"],
        "test_sha256": details["test_sha256"],
        "python": details["python"],
        "opencv": details["opencv"],
        "numpy": details["numpy"],
        "hata_gozleri": checked["hata_gozleri"],
    }


def format_markdown(payload: dict) -> str:
    """Elle kopyalamaya hazır, yalın, abartısız ve kişisel verisiz Türkçe Markdown özeti."""
    cpu = payload["cpu"]
    tidl = payload["tidl"]
    hw = payload["donanim"]
    pkg = payload["paket"]
    cmp_tc = payload["karsilastirma"]["tidl_vs_cpu"]
    cmp_pc = payload["karsilastirma"].get("cpu_vs_pc")
    total_cells = cpu["ornek_sayisi"] * 12

    lines = [
        "# T3 Gemstone O1 Ölçüm Özeti",
        "",
        f"Kapsam · {payload['kapsam']['olculen']}",
        f"Sınır · {payload['kapsam']['olculmeyen']}",
        "",
        "## Donanım ve Paket",
        "",
        f"- **Donanım** · T3 Gemstone O1 (`{hw['sistem']}/{hw['mimari']}`, SoC `{hw['soc']}`, `kart_teyitli={hw['kart_teyitli']}`, `sdk_ortami={hw['sdk_ortami']}`)",
        f"- **Ortam** · Python `{cpu['python']}`, OpenCV `{cpu['opencv']}`, NumPy `{cpu['numpy']}`, sağlayıcılar `{', '.join(hw['saglayicilar'])}`",
        f"- **TIDL paketi** · INT{pkg['bit']}, `{pkg['alt_grafik']}` alt grafik, `{pkg['atanan_dugum']}/{pkg['toplam_dugum']}` C7x düğümü",
        f"- **Model SHA256** · `{cpu['model_sha256']}`",
        f"- **Test seti SHA256** · `{cpu['test_sha256']}`",
        "",
        "## 288 Çift Ölçüm Sonuçları (Ayrı ve Ardışık)",
        "",
        "| Ölçüt | OpenCV CPU | TIDL EP |",
        "|---|---:|---:|",
        f"| Örnek sayısı | {cpu['ornek_sayisi']} | {tidl['ornek_sayisi']} |",
        f"| Hata makro F1 | %{_fmt_tr(cpu['hata_makro_f1'] * 100)} | %{_fmt_tr(tidl['hata_makro_f1'] * 100)} |",
        f"| 12/12 tam eşleşme | {cpu['tam_eslesme_sayisi']} / {cpu['ornek_sayisi']} | {tidl['tam_eslesme_sayisi']} / {tidl['ornek_sayisi']} |",
        f"| Kaçan hatalı kit | {cpu['kacan_kit']} / {cpu['hatali_kit']} | {tidl['kacan_kit']} / {tidl['hatali_kit']} |",
        f"| Yanlış alarm | {cpu['yanlis_alarm']} / {cpu['dogru_kit']} | {tidl['yanlis_alarm']} / {tidl['dogru_kit']} |",
        f"| Çift başına ortalama (ms) | {_fmt_tr(cpu['gecikme_ort_ms'])} | {_fmt_tr(tidl['gecikme_ort_ms'])} |",
        f"| Çift başına p95 (ms) | {_fmt_tr(cpu['gecikme_p95_ms'])} | {_fmt_tr(tidl['gecikme_p95_ms'])} |",
        f"| Çift/s | {_fmt_tr(cpu['fps'])} | {_fmt_tr(tidl['fps'])} |",
        "",
        "## Karar Farkı ve Hata Gözleri",
        "",
        f"- **O1 TIDL ve O1 CPU farkı** · `{cmp_tc['degisen_goz']} / {total_cells}` göz",
    ]
    if cmp_tc["degisen_ciftler"]:
        for key, slots in sorted(cmp_tc["degisen_ciftler"].items()):
            lines.append(f"  - `{key}` · `{', '.join(slots)}`")
    if cmp_pc is not None:
        lines.append(f"- **O1 CPU ve PC referans farkı** · `{cmp_pc['degisen_goz']} / {total_cells}` göz")
        for key, slots in sorted(cmp_pc["degisen_ciftler"].items()):
            lines.append(f"  - `{key}` · `{', '.join(slots)}`")
    lines.append(
        f"- **CPU hata gözleri** · {len(cpu['hata_gozleri'])} çift"
        + ("" if not cpu["hata_gozleri"] else " · " + ", ".join(f"`{k}` ({'/'.join(v)})" for k, v in sorted(cpu["hata_gozleri"].items())))
    )
    lines.append(
        f"- **TIDL hata gözleri** · {len(tidl['hata_gozleri'])} çift"
        + ("" if not tidl["hata_gozleri"] else " · " + ", ".join(f"`{k}` ({'/'.join(v)})" for k, v in sorted(tidl["hata_gozleri"].items())))
    )
    lines.append("")
    lines.append("Resmî yarışma değerlendirmesi depo kökünden ayrıca çalıştırılır (`sudo python3 olcum/calistir.py --takim yerli-yerinde`).")
    return "\n".join(lines) + "\n"


def collect_o1_evidence(
    out_dir: Path,
    *,
    root: Path = ROOT,
    strict_parity: bool = False,
    device_kwargs: dict | None = None,
    provider_checker=None,
    eval_runner=None,
) -> tuple[int, dict, str]:
    """Ön kontrolleri yapar, CPU ve TIDL 288 koşularını ayrı yürütür ve özet üretir."""
    root = Path(root)
    ok_out, resolved_out, msg_out = validate_output_dir(out_dir, root=root)
    if not ok_out or resolved_out is None:
        return EXIT_OUTPUT, {"basarili": False, "kod": EXIT_OUTPUT, "hata": msg_out}, f"[HATA] cikti · {msg_out}"

    ok_dev, dev_info, msg_dev = check_confirmed_o1(device_kwargs=device_kwargs)
    if not ok_dev:
        return EXIT_DEVICE_OR_SDK, {"basarili": False, "kod": EXIT_DEVICE_OR_SDK, "hata": msg_dev, "donanim": dev_info}, f"[HATA] cihaz · {msg_dev}"

    ok_pkg, pkg_info, msg_pkg = o1_hazir.check_bundle(
        model_path=root / "model" / "yerli-yerinde.onnx",
        artifacts_dir=root / "model" / "artifacts",
    )
    if not ok_pkg:
        return EXIT_BUNDLE, {"basarili": False, "kod": EXIT_BUNDLE, "hata": msg_pkg, "paket": pkg_info}, f"[HATA] paket · {msg_pkg}"

    checker = check_tidl_provider if provider_checker is None else provider_checker
    ok_prov, providers, msg_prov = checker()
    if not ok_prov:
        return EXIT_TIDL, {"basarili": False, "kod": EXIT_TIDL, "hata": msg_prov}, f"[HATA] tidl · {msg_prov}"

    # Ön kontroller tamam — kullanıcıya ait boş/yeni çıktı klasörünü şimdi oluştur.
    cpu_dir = resolved_out / "cpu"
    tidl_dir = resolved_out / "tidl"
    cpu_dir.mkdir(parents=True, exist_ok=True)
    tidl_dir.mkdir(parents=True, exist_ok=True)

    runner = _run_evaluate_subprocess if eval_runner is None else eval_runner
    ok_cpu, msg_cpu = runner(root, "opencv", cpu_dir / "sonuc.json")
    if not ok_cpu:
        return EXIT_VERIFY, {"basarili": False, "kod": EXIT_VERIFY, "hata": f"CPU koşusu başarısız ({msg_cpu})."}, f"[HATA] cpu · {msg_cpu}"

    ok_tidl, msg_tidl = runner(root, "tidl", tidl_dir / "sonuc.json")
    if not ok_tidl:
        return EXIT_TIDL, {"basarili": False, "kod": EXIT_TIDL, "hata": f"TIDL koşusu başarısız ({msg_tidl})."}, f"[HATA] tidl · {msg_tidl}"

    try:
        _, cpu_chk = sonuc_kontrolu.check(cpu_dir, expected="OpenCV CPU", root=root)
        tidl_vs_cpu = sonuc_kontrolu.compare_reports(cpu_dir, tidl_dir, expected="TIDL EP", root=root)
        pc_ref = root / "docs" / "olcum-pc"
        cpu_vs_pc = (
            sonuc_kontrolu.compare_reports(pc_ref, cpu_dir, expected="OpenCV CPU", root=root)
            if (pc_ref / "sonuc.json").is_file() and (pc_ref / "ayrinti.json").is_file()
            else None
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return EXIT_VERIFY, {"basarili": False, "kod": EXIT_VERIFY, "hata": f"Doğrulama hatası ({exc})."}, f"[HATA] dogrulama · {exc}"

    cpu_pack = _pack_run_metrics(cpu_dir, cpu_chk)
    tidl_pack = _pack_run_metrics(tidl_dir, tidl_vs_cpu)

    payload = {
        "basarili": True,
        "kod": EXIT_OK,
        "kapsam": {
            "olculen": (
                f"Fiziksel T3 Gemstone O1 üzerinde {cpu_pack['ornek_sayisi']} çiftlik çevrimdışı test-seti/ "
                "için src/evaluate.py ile ayrı ve ardışık OpenCV CPU ve TIDL EP koşuları."
            ),
            "olculmeyen": (
                "Resmî olcum/calistir.py yarışma koşusu, canlı kamera akışı veya güç ölçümü içermez. "
                "Sağlayıcı adı ve rapor eşitliği tüm katman yürütme zamanını tek başına kanıtlamaz."
            ),
        },
        "donanim": {
            "sistem": dev_info["sistem"],
            "mimari": dev_info["mimari"],
            "soc": dev_info["soc"],
            "kart_teyitli": dev_info["kart_teyitli"],
            "sdk_ortami": dev_info["sdk_ortami"],
            "saglayicilar": providers,
        },
        "paket": pkg_info,
        "cpu": cpu_pack,
        "tidl": tidl_pack,
        "karsilastirma": {
            "tidl_vs_cpu": {
                "degisen_goz": int(tidl_vs_cpu["degisen_goz"]),
                "degisen_ciftler": tidl_vs_cpu["degisen_ciftler"],
            },
            "cpu_vs_pc": (
                None
                if cpu_vs_pc is None
                else {
                    "degisen_goz": int(cpu_vs_pc["degisen_goz"]),
                    "degisen_ciftler": cpu_vs_pc["degisen_ciftler"],
                }
            ),
        },
    }

    md_text = format_markdown(payload)
    (resolved_out / "ozet.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (resolved_out / "ozet.md").write_text(md_text, encoding="utf-8")

    if strict_parity and tidl_vs_cpu["degisen_goz"] > 0:
        payload["basarili"] = False
        payload["kod"] = EXIT_VERIFY
        return EXIT_VERIFY, payload, md_text + f"\n[HATA] birebir · O1 TIDL ile CPU arasında {tidl_vs_cpu['degisen_goz']} göz farkı var."

    return EXIT_OK, payload, md_text


def main(argv: list[str] | None = None) -> int:
    _safe_streams()
    parser = argparse.ArgumentParser(
        description="Onaylı T3 Gemstone O1 üzerinde 288 çift CPU ve TIDL ölçüm kanıtını ayrı ve ardışık toplar."
    )
    parser.add_argument(
        "--cikti",
        type=Path,
        required=True,
        help="Proje dışında yeni ve boş çıktı klasörü (ör. /tmp/yerli-yerinde-o1-kanit)",
    )
    parser.add_argument(
        "--birebir",
        action="store_true",
        help="O1 TIDL ile O1 CPU arasında tek bir göz farkı bile varsa çıkış kodu 5 döndür",
    )
    args = parser.parse_args(argv)
    code, _, text = collect_o1_evidence(args.cikti, strict_parity=args.birebir)
    print(text.rstrip())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
