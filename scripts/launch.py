"""Start Voice Clone Lab on your own or a rented GPU. The Hugging Face Space doesn't use this file."""

import argparse
import os
import secrets
import socket
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the repo; this file lives in scripts/
sys.path.insert(0, str(ROOT))
TOKEN_FILE = ROOT / "hf_token.txt"
PASSWORD_FILE = ROOT / "password.txt"
USER = "voicelab"


def default_models_dir():
    """One shared models folder on rented machines (/workspace/models), otherwise models/ here."""
    return Path("/workspace/models") if Path("/workspace").is_dir() else ROOT / "models"


def check_port(host, port):
    """Stop before the slow model loading if the page couldn't open anyway."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            raise SystemExit(
                f"Can't use port {port}. Voice Clone Lab may already be running: stop that copy first, as it is "
                f"also using GPU memory.\nIf it's another program, choose a different port: --port {port + 1}"
            ) from None


def vast_address(port):
    """The page's address on a Vast.ai machine, which gives each port a different number on the internet."""
    ip, outside_port = os.getenv("PUBLIC_IPADDR"), os.getenv(f"VAST_TCP_PORT_{port}")
    return f"http://{ip}:{outside_port}" if ip and outside_port else None


def read_token():
    """Use the Hugging Face token in hf_token.txt, unless HF_TOKEN is already set. With a token, the Library is the
    same private dataset the Space uses for you: <username>/voice-clone-lab-library."""
    if not os.getenv("HF_TOKEN") and TOKEN_FILE.exists():
        if token := TOKEN_FILE.read_text(encoding="utf-8-sig").strip():
            os.environ["HF_TOKEN"] = token


def password_for(given):
    """The password from --password or VOICE_LAB_PASSWORD, or one made up once and kept in password.txt."""
    if given:
        return given
    if PASSWORD_FILE.exists() and (saved := PASSWORD_FILE.read_text(encoding="utf-8").strip()):
        return saved
    made = secrets.token_urlsafe(12)
    PASSWORD_FILE.write_text(made + "\n", encoding="utf-8")
    PASSWORD_FILE.chmod(0o600)
    return made


def print_login(address, listen, port, password, given):
    lines = ["Voice Clone Lab"]
    lines.append(f"Open:     {address}  (http, not https)" if address else
                 f"Open:     http://{'<this machine>' if listen else '127.0.0.1'}:{port}")
    if password:
        lines += [f"User:     {USER}", f"Password: {password}" + ("" if given else "  (kept in password.txt)")]
    width = max(map(len, lines)) + 4
    print("\n" + "=" * width + "\n" + "\n".join(f"  {line}" for line in lines) + "\n" + "=" * width + "\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen", action="store_true", help="let other devices connect (needed on rented GPUs)")
    parser.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    parser.add_argument("--password", default=os.getenv("VOICE_LAB_PASSWORD"),
                        help=f"password for the user name {USER} (or set VOICE_LAB_PASSWORD). With --listen or --share "
                             "one is always used: if you don't give one, it's made up and kept in password.txt")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="where the models are downloaded (default: /workspace/models if it exists, else models/)")
    parser.add_argument("--dry-run", action="store_true", help="placeholder audio, no GPU or model downloads")
    parser.add_argument("--info", action="store_true", help="print the address and login details, then exit")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.info:
        print_login(vast_address(args.port) if args.listen else None, args.listen, args.port,
                    password_for(args.password) if args.listen or args.share else args.password, args.password)
        return

    models = (args.models_dir or default_models_dir()).expanduser().resolve()
    models.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", str(models / "huggingface"))  # standard Hugging Face layout, shareable
    # Working files, finished audio and the local Library (when there's no HF token) live here, not in /tmp,
    # so they survive a restart and sit on the /workspace volume on rented machines.
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(data)
    tempfile.tempdir = None
    if args.dry_run:
        os.environ["VOICE_LAB_DRY_RUN"] = "1"
    read_token()

    public = args.listen or args.share
    password = password_for(args.password) if public else args.password
    host = "0.0.0.0" if args.listen else "127.0.0.1"
    check_port(host, args.port)

    print(f"Models folder: {models}\nLoading the models. The first start downloads about 21 GB.", flush=True)
    from app import CSS, HEAD, THEME, demo  # loads the models, so the settings above must come first

    demo.launch(server_name=host, server_port=args.port, share=args.share, theme=THEME, css=CSS, head=HEAD,
                auth=(USER, password) if password else None, prevent_thread_lock=True)
    print_login(vast_address(args.port) if args.listen else None, args.listen, args.port, password, args.password)
    demo.block_thread()


if __name__ == "__main__":
    main()
