"""Upload clips to YouTube with the official YouTube Data API (free, your own Google project).

Secrets never live in the repo: the OAuth client file and one token per channel are kept in
~/.cliprank/ (override with CLIPRANK_HOME), and token files are readable by you only.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
          "https://www.googleapis.com/auth/youtube.readonly"]
CC_BY_URL = "https://creativecommons.org/licenses/by/3.0/"
TITLE_MAX = 100
DESCRIPTION_MAX = 4900          # YouTube allows 5000 bytes; leave room
RETRY_STATUS = {500, 502, 503, 504}


def home() -> Path:
    return Path(os.environ.get("CLIPRANK_HOME", Path.home() / ".cliprank"))


def client_secret_path() -> Path:
    return home() / "client_secret.json"


def token_path(channel: str) -> Path:
    return home() / "tokens" / f"{channel}.json"


# --- text -------------------------------------------------------------------------------------

def _clean(text: str) -> str:
    """YouTube rejects < and > in titles and descriptions."""
    return re.sub(r"\s+", " ", text.replace("<", "").replace(">", "")).strip()


def source_topic(source: dict) -> str:
    """The most specific part of the source title, to tell viewers what the clip is about.

    'Crash at Over 110 MPH | The Santiago de Compostela Derailment | Plainly Difficult'
    -> 'The Santiago de Compostela Derailment' (the part with the most capitalised names,
    leaving out the channel's own name).
    """
    title = _clean(source.get("title") or "")
    channel = _clean(source.get("channel") or "").lower()
    parts = [p.strip() for p in re.split(r"\s+[|•·–—-]\s+|:\s+", title)]
    parts = [p for p in parts if p and p.lower() != channel]
    if not parts:
        return ""

    def names(part: str) -> int:
        return sum(w[:1].isupper() for w in part.split()[1:])
    return max(parts, key=names)   # max keeps the earliest on ties


def clip_title(clip: dict, source: dict) -> str:
    """The clip's hook, then what it is about: 'Hook | Source topic', within YouTube's limit.

    The hook comes first because Shorts show only the start of a title.
    """
    hook = _clean(clip.get("title") or "")
    topic = source_topic(source)
    if not hook:
        title = topic or _clean(source.get("title") or "") or "Clip"
    elif topic and topic.lower() not in hook.lower() and len(hook) + 3 + len(topic) <= TITLE_MAX:
        title = f"{hook} | {topic}"
    else:
        title = hook
    if len(title) > TITLE_MAX:
        title = title[:TITLE_MAX - 1].rsplit(" ", 1)[0] + "…"
    return title


def clip_description(clip: dict, source: dict, extra_tags: list[str] | None = None,
                     style: str = "none", commentary: bool = False) -> str:
    """Quote, then the credit and change note the CC BY licence asks for."""
    quote = _clean(clip.get("text") or "")
    if len(quote) > 300:
        quote = quote[:300].rsplit(" ", 1)[0] + "…"
    tags = " ".join("#" + re.sub(r"[^\w]", "", t) for t in ["shorts", *(extra_tags or [])] if t)
    lines = [
        quote, "",
        f"Clip from \"{_clean(source.get('title') or '')}\" by {_clean(source.get('channel') or 'the original creator')}",
        source.get("url") or "",
        f"Licence: Creative Commons Attribution 3.0 (CC BY), {CC_BY_URL}",
        "Changes: cut to a short clip, reframed to 9:16, "
        + ("redrawn in a cartoon style with video filters, " if style == "cartoon" else "")
        + ("our own voice commentary added, " if commentary else "")
        + "captions and a title added.",
        "", tags,
    ]
    text = "\n".join(lines).strip()
    return text[:DESCRIPTION_MAX]


def video_body(title: str, description: str, privacy: str, publish_at: str | None, category_id: str,
               tags: list[str], language: str | None) -> dict:
    """Request body for videos.insert. A scheduled video must be private until publish_at."""
    status = {"privacyStatus": "private" if publish_at else privacy, "selfDeclaredMadeForKids": False}
    if publish_at:
        status["publishAt"] = publish_at
    snippet = {"title": title, "description": description, "categoryId": category_id, "tags": tags[:15]}
    if language:
        snippet["defaultLanguage"] = snippet["defaultAudioLanguage"] = language
    return {"snippet": snippet, "status": status}


# --- auth -------------------------------------------------------------------------------------

def login(channel: str) -> dict:
    """Open the browser so you can sign in and pick the YouTube channel this name posts to."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    secret = client_secret_path()
    if not secret.exists():
        raise RuntimeError(f"{secret} not found. Create an OAuth client (Desktop app) in Google Cloud, "
                           f"download its JSON and save it there. See AUTOPILOT.md.")
    check_client_secret(secret)
    flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline", open_browser=True)
    me = whoami(creds)
    _save_token(channel, creds, me)
    return me


def check_client_secret(path: Path) -> None:
    """Catch the usual setup mistakes with a message that says how to fix them."""
    try:
        data = json.loads(path.read_text())
    except ValueError:
        raise RuntimeError(f"{path} is not valid JSON: download the client file again") from None
    if "web" in data:
        raise RuntimeError("this is a 'Web application' OAuth client; ClipRank needs a 'Desktop app' "
                           "client. Create one in Google Auth Platform > Clients and download its JSON.")
    if "installed" not in data or not data["installed"].get("client_secret"):
        raise RuntimeError(f"{path} is not a Desktop app OAuth client file with a secret")
    os.chmod(path, 0o600)


def whoami(creds) -> dict:
    from googleapiclient.discovery import build
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    items = yt.channels().list(part="snippet", mine=True).execute().get("items", [])
    if not items:
        raise RuntimeError("this Google account has no YouTube channel")
    return {"youtube_channel_id": items[0]["id"], "youtube_title": items[0]["snippet"]["title"]}


def _save_token(channel: str, creds, me: dict) -> None:
    path = token_path(channel)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    data = {"credentials": json.loads(creds.to_json()), **me}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def credentials(channel: str):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    path = token_path(channel)
    if not path.exists():
        raise RuntimeError(f"channel {channel} is not signed in: run `cliprank channel login {channel}`")
    data = json.loads(path.read_text())
    creds = Credentials.from_authorized_user_info(data["credentials"], SCOPES)
    if not creds.valid:
        creds.refresh(Request())   # raises RefreshError if the sign-in was revoked or expired
        _save_token(channel, creds, {k: v for k, v in data.items() if k != "credentials"})
    return creds


def signed_in_as(channel: str) -> dict | None:
    path = token_path(channel)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return {k: v for k, v in data.items() if k != "credentials"}


# --- upload -----------------------------------------------------------------------------------

def upload(creds, file: Path, body: dict, max_retries: int = 5) -> str:
    """Resumable upload with retries on server errors. Returns the new video id."""
    import httplib2
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    media = MediaFileUpload(str(file), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    request = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    response, attempt = None, 0
    while response is None:
        try:
            _, response = request.next_chunk()
        except (HttpError, OSError, httplib2.HttpLib2Error) as e:
            retryable = not isinstance(e, HttpError) or e.resp.status in RETRY_STATUS
            if not retryable or attempt >= max_retries:
                raise
            attempt += 1
            time.sleep(min(2 ** attempt, 60) + random.random())   # resumable: continues where it stopped
    if "id" not in response:
        raise RuntimeError(f"upload finished without a video id: {response}")
    return response["id"]
