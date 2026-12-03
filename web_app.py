"""Entry point for the Myanmar AI Auto-Dubbing Local Web App."""

import argparse
from dub_modules.web_server import serve_web_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Myanmar AI Auto-Dubbing Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN access)")
    parser.add_argument("--port", type=int, default=7860, help="Preferred port (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()
    serve_web_app(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
