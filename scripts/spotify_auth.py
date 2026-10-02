"""One-time Spotify login. Produces a refresh token and writes it into .env.

Client credentials can only read the public catalogue. Creating a playlist and
pressing play are user-scoped actions, so they need the authorization-code
flow: you log in once in a browser, and we keep the refresh token.

    python scripts/spotify_auth.py

Needs http://127.0.0.1:8888/callback registered as a redirect URI on the app.
"""

from __future__ import annotations

import base64
import os
import secrets
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".env"
load_dotenv(ENV)

CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "")
REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback")

# Exactly what the three agents need, and nothing more. The DJ never deletes,
# never reads your email, never touches your followers.
SCOPES = " ".join([
    "playlist-modify-private",    # playlist_agent: create
    "playlist-modify-public",     # playlist_agent: create, add
    "user-read-playback-state",   # playback_agent: find the device
    "user-modify-playback-state",  # playback_agent: press play
])

_result: dict[str, str] = {}


class Callback(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        query = urllib.parse.urlparse(self.path).query
        params = urllib.parse.parse_qs(query)
        _result.update({k: v[0] for k, v in params.items()})
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        ok = "code" in _result
        body = (
            "<h2>Spotify connected.</h2><p>You can close this tab.</p>"
            if ok else
            f"<h2>Login failed.</h2><pre>{_result}</pre>"
        )
        self.wfile.write(body.encode())

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main() -> int:
    if not CLIENT_ID or not CLIENT_SECRET:
        print("SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET must be set in .env")
        return 1

    state = secrets.token_urlsafe(16)
    auth_url = "https://accounts.spotify.com/authorize?" + urllib.parse.urlencode({
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        # Force the consent screen, so re-running this actually re-prompts
        # instead of silently reusing a grant with narrower scopes.
        "show_dialog": "true",
    })

    print("\nOpen this URL and approve:\n")
    print(auth_url)
    print()
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass

    port = urllib.parse.urlparse(REDIRECT_URI).port or 8888
    print(f"waiting for the redirect on 127.0.0.1:{port} ...")
    server = HTTPServer(("127.0.0.1", port), Callback)
    server.handle_request()

    if _result.get("state") != state:
        print(f"state mismatch — got {_result.get('state')!r}, expected {state!r}")
        return 1
    if "code" not in _result:
        print(f"no code returned: {_result}")
        return 1

    basic = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    token = httpx.post(
        "https://accounts.spotify.com/api/token",
        data={
            "grant_type": "authorization_code",
            "code": _result["code"],
            "redirect_uri": REDIRECT_URI,
        },
        headers={"Authorization": f"Basic {basic}"},
        timeout=30,
    )
    if token.status_code != 200:
        print(f"token exchange failed: {token.status_code} {token.text[:300]}")
        return 1

    payload = token.json()
    refresh = payload["refresh_token"]

    # Confirm it actually works before claiming success.
    me = httpx.get(
        "https://api.spotify.com/v1/me",
        headers={"Authorization": f"Bearer {payload['access_token']}"},
        timeout=30,
    ).json()

    lines = ENV.read_text().splitlines() if ENV.exists() else []
    lines = [ln for ln in lines if not ln.startswith("SPOTIFY_REFRESH_TOKEN=")]
    lines.append(f"SPOTIFY_REFRESH_TOKEN={refresh}")
    ENV.write_text("\n".join(lines) + "\n")

    print(f"\nconnected as : {me.get('display_name')}  ({me.get('id')})")
    print(f"product      : {me.get('product')}   <- must be 'premium' for playback")
    print(f"scopes       : {payload.get('scope')}")
    print(f"\nrefresh token written to {ENV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
