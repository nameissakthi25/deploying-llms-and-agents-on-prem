"""The six Spotify calls the DJ can make. One function per endpoint.

Deliberately our own thin layer rather than a community MCP server. Two
reasons, both of which show up on screen:

  1. The allowlist on the next slide is only meaningful if the tool surface is
     small. A server with 47 tools hands every agent everything, and the
     supervisor reads all 47 descriptions on every turn.
  2. There is no delete here. Not disabled, not filtered out -- absent, and
     the OAuth grant has no delete scope either. "Delete my playlists" cannot
     be executed by this process even if every other guard failed.
"""

from __future__ import annotations

import base64
import os
import threading
import time

import httpx

API = "https://api.spotify.com/v1"

_token: dict[str, float | str] = {"value": "", "expires_at": 0.0}
_lock = threading.Lock()


class SpotifyError(RuntimeError):
    """A Spotify call failed. Carries enough to debug it from a trace."""


def _access_token() -> str:
    """Swap the refresh token for an access token, and cache it until it expires."""
    with _lock:
        if _token["value"] and time.time() < float(_token["expires_at"]) - 60:
            return str(_token["value"])

        cid = os.environ["SPOTIFY_CLIENT_ID"]
        secret = os.environ["SPOTIFY_CLIENT_SECRET"]
        refresh = os.environ.get("SPOTIFY_REFRESH_TOKEN", "")
        if not refresh:
            raise SpotifyError("no SPOTIFY_REFRESH_TOKEN — run scripts/spotify_auth.py")

        basic = base64.b64encode(f"{cid}:{secret}".encode()).decode()
        r = httpx.post(
            "https://accounts.spotify.com/api/token",
            data={"grant_type": "refresh_token", "refresh_token": refresh},
            headers={"Authorization": f"Basic {basic}"},
            timeout=20,
        )
        if r.status_code != 200:
            raise SpotifyError(f"token refresh failed: {r.status_code} {r.text[:200]}")
        body = r.json()
        _token["value"] = body["access_token"]
        _token["expires_at"] = time.time() + body.get("expires_in", 3600)
        return str(_token["value"])


def _call(method: str, path: str, **kw) -> dict:
    r = httpx.request(
        method,
        f"{API}{path}",
        headers={"Authorization": f"Bearer {_access_token()}"},
        timeout=30,
        **kw,
    )
    if r.status_code == 403 and path.startswith("/me/player"):
        raise SpotifyError(
            f"{method} {path} refused (403). Playback needs Spotify Premium "
            f"and an active device: {r.text[:160]}"
        )
    if r.status_code >= 400:
        raise SpotifyError(f"{method} {path} -> {r.status_code}: {r.text[:200]}")
    return r.json() if r.content else {}


# --- the tools -------------------------------------------------------------

# Spotify caps search at 10 results per call for apps in Development Mode.
# Asking for 11 is a 400 "Invalid limit", not a truncated list -- so clamp
# rather than let the model's own number decide. A 20-track playlist is
# therefore two or three searches, which is how the discovery agent behaves.
SEARCH_LIMIT_MAX = 10


def search_tracks(query: str, limit: int = SEARCH_LIMIT_MAX) -> list[dict]:
    """Search Spotify's catalogue. Returns tracks with their URIs.

    The URI is the part that matters: every later call takes URIs, never names,
    so a hallucinated track title cannot become a track in the playlist.
    """
    limit = max(1, min(int(limit), SEARCH_LIMIT_MAX))
    data = _call("GET", "/search", params={"q": query, "type": "track", "limit": limit})
    return [
        {
            "name": t["name"],
            "artist": ", ".join(a["name"] for a in t["artists"]),
            "uri": t["uri"],
            "year": (t.get("album", {}).get("release_date") or "")[:4],
        }
        for t in data.get("tracks", {}).get("items", [])
    ]


def create_playlist(name: str, description: str = "") -> dict:
    """Create a new private playlist on the logged-in account.

    Note the endpoint. The documented-for-years POST /users/{id}/playlists now
    answers 403 Forbidden with an empty message, even with playlist-modify-*
    granted; POST /me/playlists is the one that works. This is the exact reason
    the community spotify-mcp server can no longer create playlists.
    """
    pl = _call(
        "POST",
        "/me/playlists",
        json={"name": name, "description": description, "public": False},
    )
    return {"playlist_id": pl["id"], "name": pl["name"], "url": pl["external_urls"]["spotify"]}


def add_tracks(playlist_id: str, uris: list[str]) -> dict:
    """Add tracks to a playlist. Spotify takes at most 100 at a time.

    The path is /items, not the long-documented /tracks -- that one answers
    403 Forbidden now. The BODY key is still "uris" though, not "items":
    sending {"items": [...]} to /items fails with "No uris provided". Half
    renamed, which is why the community server's remove tool is broken too.
    """
    if not uris:
        raise SpotifyError("add_tracks called with no uris")
    _call("POST", f"/playlists/{playlist_id}/items", json={"uris": uris[:100]})
    return {"playlist_id": playlist_id, "added": len(uris[:100])}


def list_devices() -> list[dict]:
    """Which Spotify Connect devices can be played on right now.

    A Web Player that has never played anything does not appear here. Open the
    tab and press play once, and it shows up.
    """
    data = _call("GET", "/me/player/devices")
    return [
        {"id": d["id"], "name": d["name"], "type": d["type"], "active": d["is_active"]}
        for d in data.get("devices", [])
    ]


def start_playback(playlist_id: str, device_id: str | None = None) -> dict:
    """Play a playlist, on a named device.

    We pass device_id explicitly rather than relying on "whatever is active" --
    an idle Web Player is the single most common way this fails live.
    """
    devices = list_devices()
    if not devices:
        raise SpotifyError(
            "no Spotify device is available. Open the Spotify web player, "
            "press play on anything once, then retry."
        )
    target = device_id or next(
        (d["id"] for d in devices if d["active"]), devices[0]["id"]
    )
    _call(
        "PUT",
        "/me/player/play",
        params={"device_id": target},
        json={"context_uri": f"spotify:playlist:{playlist_id}"},
    )
    chosen = next((d for d in devices if d["id"] == target), {})
    return {"playing": True, "device": chosen.get("name", target)}
