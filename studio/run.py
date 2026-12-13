"""Portable PhotoAgent Studio launcher. Configuration must precede the server import."""
import argparse
import os
from pathlib import Path
import re
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent


def load_env(path=None):
    if os.environ.get("PHOTOAGENT_NO_DOTENV", "").strip() in ("1", "true", "TRUE", "yes"):
        return
    candidates = [Path(path)] if path is not None else [Path.cwd() / ".env", ROOT / ".env"]
    for cand in candidates:
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key):
                continue
            if value.startswith(("'", '"')):
                quote = value[0]
                end = value.rfind(quote)
                if end < 1:
                    raise ValueError(f"Unclosed quote for {key}")
                value = value[1:end]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
            os.environ.setdefault(key, value)
        break


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Launch PhotoAgent Studio (Infinite Canvas)")
    parser.add_argument("--host", default=os.getenv("PHOTOAGENT_WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.getenv("PHOTOAGENT_WEB_PORT", "8805"))
    parser.add_argument("--no-auth", action="store_true", help="Single-user loopback development only")
    parser.add_argument("--allow-owner-admin", action="store_true", help="Allow owner profile administration")
    parser.add_argument("--open", action="store_true", help="Open Studio in the default browser")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    args.no_auth |= os.getenv("PHOTOAGENT_REQUIRE_AUTH", "1").strip() == "0"
    if args.no_auth and args.host.lower() not in ("127.0.0.1", "localhost", "::1"):
        parser.error("Authentication can only be disabled on loopback (127.0.0.1, localhost or ::1)")
    return args


def banner(args, token_path):
    host = f"[{args.host}]" if ":" in args.host else args.host
    home = f"http://{host}:{args.port}/"
    print(f"\nPhotoAgent Studio (Infinite Canvas)\n  Studio    {home}#studio\n  Homepage  {home}")
    if args.no_auth:
        print("  Authentication disabled for single-user local development only.", flush=True)
    else:
        print(f"  Sign in with the access token from {token_path.absolute()}")
        print("  For solo loopback use, launch with: photoagent-studio --no-auth --open", flush=True)
    if args.open:
        webbrowser.open(home + "#studio")


def main(argv=None):
    load_env()
    args = parse_args(argv)
    os.environ.update(PHOTOAGENT_WEB_HOST=args.host, PHOTOAGENT_WEB_PORT=str(args.port))
    if args.no_auth:
        os.environ["PHOTOAGENT_REQUIRE_AUTH"] = "0"
    if args.allow_owner_admin:
        os.environ["PHOTOAGENT_ALLOW_OWNER_ADMIN"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import server
    server.main(on_ready=lambda: banner(args, server.TOKEN_PATH))


if __name__ == "__main__":
    main()
