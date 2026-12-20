"""Local interactive preview. Starts the station but never activates a camera."""
import argparse
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _safe_streams():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def main():
    _safe_streams()
    p = argparse.ArgumentParser(description="Yerli Yerinde yerel prova başlatıcısı (kamera izni istemez)")
    p.add_argument("--tarayicisiz", action="store_true", help="Yalnızca yerel sunucuyu başlat")
    p.add_argument("--port", type=int, default=0, help="Boş port için 0")
    args = p.parse_args()
    try:
        from app import create_server
    except ImportError as e:
        sys.exit(
            f"Eksik Python bağımlılığı ({e}).\n"
            "Kurulum için proje klasöründe şu komutu çalıştırın:\n"
            "  python -m pip install -r requirements.txt"
        )
    server = create_server(port=args.port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(
        f"Yerli Yerinde | {url}\n"
        f"Motor: {server.state.engine.name} | Açılış modu: Sentetik Prova (kamera izni istenmez)\n"
        "Sunucuyu durdurmak için Ctrl+C tuşlarına basın.",
        flush=True,
    )
    try:
        if not args.tarayicisiz:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.state.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
