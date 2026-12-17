#!/usr/bin/env python3
"""
render_server.py - standalone Edge-TTS HTTP server for Render.com (or any host).

Speaks exactly the same HTTP API as the Cloudflare Worker (worker/src/index.js),
so the bot treats it as one more engine in its fleet:

    GET  /                 -> "OK" (2 bytes - keep-alive ping, saves bandwidth)
    GET  /health           -> JSON status (runtime: "render")
    GET  /stats            -> JSON counters                       (API key)
    GET  /voices           -> voice catalogue (?locale ?lang ?gender ?q)  (API key)
    GET  /voices/locales   -> locales with voice counts             (API key)
    POST /tts              -> audio/mpeg (X-Duration-Ms ...)        (API key)
    POST /tts/stream       -> chunked audio/mpeg                    (API key)

Errors are JSON {"error", "status", "request_id", "kind"} with
X-Error-Kind: throttle|transient and Retry-After where it applies - the same
contract the bot already understands.

Unlike a Cloudflare Worker there is no 10 ms CPU limit, so one request may be
long (MAX_TEXT_LENGTH, default 20000 chars): the text is cut into <= PIECE_BYTES
pieces at sentence boundaries, the pieces are voiced in parallel
(PIECE_PARALLELISM) on at most MAX_WEBSOCKETS Edge connections server-wide,
each piece is ~2000 bytes so a 3600-byte bot chunk is voiced as two
parallel pieces (half the latency), every piece is retried, and a piece that keeps timing out / returning no audio is
bisected and the halves retried.  Nothing is cached (audiobook text never
repeats; caching would only cost RAM on a 512 MB instance).

Dependencies: aiohttp + edge-tts only (requirements-render.txt).
Environment: PORT, API_KEY, MAX_TEXT_LENGTH, MAX_CONCURRENCY, MAX_WEBSOCKETS,
PIECE_BYTES, PIECE_PARALLELISM, RETRIES, ATTEMPT_TIMEOUT, REQUEST_TIMEOUT,
DEFAULT_VOICE, ENABLE_CORS, LOG_LEVEL.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import random
import re
import time
import unicodedata
import uuid
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl

from aiohttp import web

try:
    import edge_tts
    from edge_tts import exceptions as edge_exc
except Exception:  # noqa: BLE001 - /health still answers and says why /tts cannot work
    edge_tts = None
    edge_exc = None

VERSION = "5.6.0-render"
RUNTIME = "render"
CAPABILITIES = ["multilingual", "dynamic_tuning", "stream", "bisect"]
OUTPUT_FORMAT = "audio-24khz-48kbitrate-mono-mp3"  # the only format python edge-tts produces
MP3_BYTES_PER_SEC = 48_000 // 8
TUNING_LIMITS = {"piece_bytes": [500, 4000], "piece_parallelism": [1, 8], "retries": [1, 4], "cache_ttl": [0, 86400]}
MAX_BODY_BYTES = 2 * 1024 * 1024
VOICE_CACHE_TTL = 6 * 3600
VOICE_RETRY_SECS = 300
BISECT_MIN_BYTES = 240
BISECT_MAX_DEPTH = 3


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(str(os.environ.get(name, "")).strip() or default)
    except ValueError:
        v = default
    return max(lo, min(v, hi))


def _env_bool(name: str, default: bool) -> bool:
    v = str(os.environ.get(name, "")).strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


class Config:
    def __init__(self) -> None:
        self.port = _env_int("PORT", 10000, 1, 65535)
        self.api_key = (os.environ.get("API_KEY") or "").strip()
        self.max_text_length = _env_int("MAX_TEXT_LENGTH", 20000, 100, 200_000)
        self.max_concurrency = _env_int("MAX_CONCURRENCY", 10, 1, 64)       # /tts requests at once
        self.max_websockets = _env_int("MAX_WEBSOCKETS", 24, 1, 128)        # Edge connections at once
        self.piece_bytes = _env_int("PIECE_BYTES", 2000, *TUNING_LIMITS["piece_bytes"])
        self.piece_parallelism = _env_int("PIECE_PARALLELISM", 4, *TUNING_LIMITS["piece_parallelism"])
        self.retries = _env_int("RETRIES", 3, *TUNING_LIMITS["retries"])
        self.attempt_timeout = _env_int("ATTEMPT_TIMEOUT", 150, 10, 600)    # one Edge websocket
        self.request_timeout = _env_int("REQUEST_TIMEOUT", 900, 30, 3600)   # one whole /tts
        self.default_voice = (os.environ.get("DEFAULT_VOICE") or "hi-IN-MadhurNeural").strip()
        self.cors = _env_bool("ENABLE_CORS", True)


log = logging.getLogger("render_server")

# ---------------------------------------------------------------------------
# Validation (port of worker/src/validate.js - the 400 messages are stable API)
# ---------------------------------------------------------------------------
RATE_RE = re.compile(r"^[+-]\d{1,3}%$")
PITCH_RE = re.compile(r"^[+-]\d{1,3}Hz$")
VOLUME_RE = re.compile(r"^[+-]\d{1,3}%$")
VOICE_RE = re.compile(r"^(?=.{5,100}$)[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,}){1,3}-[A-Za-z0-9:]*[A-Za-z][A-Za-z0-9:]*$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Speech-hostile characters Edge chokes on (C1 controls, non-characters, lone surrogates).
INCOMPATIBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f￾￿\ud800-\udfff]")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NL_RE = re.compile(r"\n{3,}")
WORD_RE = re.compile(r"[^\W]", re.UNICODE)  # letter, digit or underscore in any script

SCRIPT_BLOCKS = [
    ("hi", 0x0900, 0x097F), ("bn", 0x0980, 0x09FF), ("pa", 0x0A00, 0x0A7F), ("gu", 0x0A80, 0x0AFF),
    ("or", 0x0B00, 0x0B7F), ("ta", 0x0B80, 0x0BFF), ("te", 0x0C00, 0x0C7F), ("kn", 0x0C80, 0x0CFF),
    ("ml", 0x0D00, 0x0D7F), ("ur", 0x0600, 0x06FF), ("ur", 0x0750, 0x077F),
]
SCRIPT_VOICE_LANGS = {
    "hi": ["hi", "mr", "ne"], "bn": ["bn"], "gu": ["gu"], "ta": ["ta"], "te": ["te"], "kn": ["kn"],
    "ml": ["ml"], "ur": ["ur"], "pa": ["hi", "mr", "ne"], "or": ["hi", "mr", "ne"],
}
SCRIPT_NAMES = {
    "hi": "Devanagari (Hindi)", "bn": "Bengali", "gu": "Gujarati", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "ur": "Urdu", "pa": "Punjabi", "or": "Odia", "en": "Latin",
}


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    return MULTI_NL_RE.sub("\n\n", text).strip()


def detect_script(text: str, sample: int = 20_000) -> Optional[str]:
    counts: Dict[str, int] = {}
    for i, ch in enumerate(text):
        if i >= sample:
            break
        if not unicodedata.category(ch).startswith("L"):
            continue
        o = ord(ch)
        if o < 0x0250:
            counts["en"] = counts.get("en", 0) + 1
            continue
        for lang, lo, hi in SCRIPT_BLOCKS:
            if lo <= o <= hi:
                counts[lang] = counts.get(lang, 0) + 1
                break
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def is_multilingual_voice(voice: str) -> bool:
    return "MultilingualNeural" in voice


def voice_can_read(voice: str, script: Optional[str]) -> bool:
    if is_multilingual_voice(voice) or script in (None, "en"):
        return True
    allowed = SCRIPT_VOICE_LANGS.get(script)
    return not allowed or voice.split("-", 1)[0].lower() in allowed


def _flag(v: Any) -> bool:
    return v is True or v == 1 or str(v if v is not None else "").strip().lower() in ("1", "true", "yes", "on")


def _falsy(v: Any) -> bool:
    return v is False or v == 0 or str(v if v is not None else "").strip().lower() in ("0", "false", "no", "off")


def validate_params(payload: Dict[str, Any], max_text_length: int, default_voice: str,
                    known_voices: Optional[set] = None) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    raw = payload.get("text")
    if not isinstance(raw, str):
        return None, "Field 'text' must be a string"
    text = normalize_text(raw)
    if not text:
        return None, "Field 'text' is required and cannot be empty"
    if len(text) > max_text_length:
        return None, f"Text too long ({len(text)} chars). Maximum is {max_text_length}"
    if not WORD_RE.search(text):
        return None, "Text contains no pronounceable characters (symbols/punctuation only)"

    def s(k: str, d: str) -> str:
        v = payload.get(k)
        v = "" if v is None else str(v)
        return (v or d).strip().replace(" ", "")

    voice = (str(payload.get("voice") or "") or default_voice).strip()
    rate, pitch, volume = s("rate", "+0%"), s("pitch", "+0Hz"), s("volume", "+0%")
    rate = rate if rate[:1] in "+-" else "+" + rate
    pitch = pitch if pitch[:1] in "+-" else "+" + pitch
    volume = volume if volume[:1] in "+-" else "+" + volume
    if not VOICE_RE.match(voice):
        return None, f"Invalid voice name: '{voice}' (example: hi-IN-MadhurNeural)"
    bypass = _falsy(payload.get("strict")) or _flag(payload.get("bypass_script_check"))
    if not bypass and known_voices and voice not in known_voices:
        return None, f"Unknown voice: '{voice}'. Use GET /voices to list available voices"
    script = detect_script(text)
    if not bypass and not voice_can_read(voice, script):
        return None, (f"Voice '{voice}' cannot pronounce {SCRIPT_NAMES.get(script, script)} text "
                      "(Edge-TTS returns silence). Use a matching voice, e.g. hi-IN-MadhurNeural")

    def in_range(v: str, lo: int, hi: int) -> bool:
        try:
            return lo <= int(v) <= hi
        except ValueError:
            return False

    if not RATE_RE.match(rate) or not in_range(rate[:-1], -99, 200):
        return None, f"Invalid rate: '{rate}' (example: +20% or -10%)"
    if not PITCH_RE.match(pitch) or not in_range(pitch[:-2], -100, 100):
        return None, f"Invalid pitch: '{pitch}' (example: +10Hz or -5Hz)"
    if not VOLUME_RE.match(volume) or not in_range(volume[:-1], -100, 100):
        return None, f"Invalid volume: '{volume}' (example: +30% or -10%)"
    return {"text": text, "voice": voice, "rate": rate, "pitch": pitch, "volume": volume}, None


class Tuning:
    """Per-request knobs (clamped like the Worker's applyTuning)."""

    def __init__(self, piece_bytes: int, piece_parallelism: int, retries: int):
        self.piece_bytes = piece_bytes
        self.piece_parallelism = piece_parallelism
        self.retries = retries


def apply_tuning(cfg: Config, payload: Dict[str, Any]) -> Tuple[Optional[Tuning], Optional[str]]:
    t = Tuning(cfg.piece_bytes, cfg.piece_parallelism, cfg.retries)
    for key in ("piece_bytes", "piece_parallelism", "retries"):
        if payload.get(key) in (None, ""):
            continue
        try:
            n = int(float(payload[key]))
        except (TypeError, ValueError):
            return None, f"Invalid {key}: must be a number"
        lo, hi = TUNING_LIMITS[key]
        setattr(t, key, max(lo, min(n, hi)))
    # cache_ttl is accepted for compatibility and ignored (nothing is cached here).
    fmt = str(payload.get("output_format") or "").strip()
    if fmt and fmt != OUTPUT_FORMAT:
        return None, f"Invalid output_format: '{fmt}' (this server produces {OUTPUT_FORMAT} only)"
    return t, None


# ---------------------------------------------------------------------------
# Text pieces
# ---------------------------------------------------------------------------
_SENT_END_RE = re.compile(r"[.!?।॥؟。…;:]+[\"'”’»)\]]*(?:\s+|$)")


def utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _prefix_fitting(text: str, max_bytes: int) -> int:
    """Number of chars of ``text`` whose UTF-8 encoding fits in ``max_bytes`` (never splits a code point)."""
    return len(text.encode("utf-8")[:max_bytes].decode("utf-8", "ignore"))


def is_speakable(text: str) -> bool:
    return bool(WORD_RE.search(text))


def split_pieces(text: str, max_bytes: int) -> List[str]:
    """Cut ``text`` into speakable pieces of <= ``max_bytes`` UTF-8 bytes at sentence
    ends, else whitespace, else a hard (code-point safe) cut.  Nothing speakable is lost."""
    text = INCOMPATIBLE_RE.sub(" ", text).strip()
    out: List[str] = []
    rest = text
    while rest:
        if utf8_len(rest) <= max_bytes:
            out.append(rest)
            break
        n = _prefix_fitting(rest, max_bytes)
        window = rest[:n]
        floor = int(n * 0.3)
        cut = 0
        for m in _SENT_END_RE.finditer(window):
            cut = m.end()
        if cut <= floor:
            ws = max(window.rfind(" "), window.rfind("\n"))
            cut = ws + 1 if ws > floor else n
        piece, rest = rest[:cut].strip(), rest[cut:].lstrip()
        if piece:
            out.append(piece)
    return [p for p in out if is_speakable(p)]


def bisect_text(text: str) -> Tuple[str, str]:
    """Split at the sentence end nearest the middle, else whitespace, else the middle."""
    mid = len(text) // 2
    best = -1
    for m in _SENT_END_RE.finditer(text):
        e = m.end()
        if 0 < e < len(text) and (best < 0 or abs(e - mid) < abs(best - mid)):
            best = e
    if best < 0:
        for m in re.finditer(r"\s+", text):
            e = m.end()
            if 0 < e < len(text) and (best < 0 or abs(e - mid) < abs(best - mid)):
                best = e
    if best < 0:
        best = mid
    return text[:best].strip(), text[best:].strip()


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Throttled(Exception):
    def __init__(self, retry_after: int, detail: str):
        super().__init__(detail)
        self.retry_after = retry_after


class Transient(Exception):
    pass


def classify_error(exc: BaseException) -> str:
    """throttle (Microsoft 403/429) | bisect (timeout / no audio: retry smaller) | transient."""
    status = getattr(exc, "status", None)
    if isinstance(status, int) and status in (403, 429):
        return "throttle"
    low = f"{type(exc).__name__} {exc}".lower()
    if re.search(r"\b(403|429)\b", low) and ("handshake" in low or "invalid response status" in low
                                                or "forbidden" in low or "too many" in low):
        return "throttle"
    if isinstance(exc, asyncio.TimeoutError):
        return "bisect"
    # ConnectionClosedBeforeAudio subclasses NoAudioReceived, but it means Microsoft
    # dropped the socket (overload / rate limit), not that the text is bad: splitting
    # it only multiplies requests, so it is a plain retry.
    closed = getattr(edge_exc, "ConnectionClosedBeforeAudio", None) if edge_exc is not None else None
    if closed is not None and isinstance(exc, closed):
        return "transient"
    if "connectionclosedbeforeaudio" in low or "closed the connection before sending any audio" in low:
        return "transient"
    if edge_exc is not None and isinstance(exc, (edge_exc.NoAudioReceived,)):
        return "bisect"
    if "timeout" in low or "timed out" in low or "noaudioreceived" in low:
        return "bisect"
    return "transient"


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self) -> None:
        self.requests = self.success = self.failed = self.rejected = 0
        self.chars = self.audio_bytes = 0
        self.total_latency = 0.0
        self.last_error: Optional[str] = None
        self.last_error_at: Optional[str] = None

    def record(self, ok: bool, chars: int = 0, nbytes: int = 0, latency: float = 0.0,
               error: Optional[str] = None) -> None:
        self.requests += 1
        if ok:
            self.success += 1
            self.chars += chars
            self.audio_bytes += nbytes
            self.total_latency += latency
        else:
            self.failed += 1
            self.last_error = (error or "")[:300]
            self.last_error_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def snapshot(self) -> Dict[str, Any]:
        return {
            "requests_total": self.requests, "success": self.success, "failed": self.failed,
            "rejected": self.rejected, "cache_hits": 0, "characters_synthesised": self.chars,
            "audio_bytes_served": self.audio_bytes,
            "avg_latency_seconds": round(self.total_latency / self.success, 3) if self.success else 0,
            "last_error": self.last_error, "last_error_at": self.last_error_at,
        }


def _rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/statm") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576, 1)
    except (OSError, ValueError, IndexError):
        return None


class Engine:
    """Edge-TTS synthesis with piece parallelism, retries, bisection and throttle bookkeeping."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ws_slots = asyncio.Semaphore(cfg.max_websockets)
        self.active = 0
        self.throttle_events = 0
        self.last_throttle_at = 0.0
        self.voices: List[Dict[str, Any]] = []
        self.voice_names: set = set()
        self.voices_ts = 0.0
        self.voices_failed_at = 0.0
        self._voices_task: Optional[asyncio.Task] = None
        self.started = time.time()

    # -- voices ------------------------------------------------------------
    async def get_voices(self) -> List[Dict[str, Any]]:
        if self.voices and time.time() - self.voices_ts < VOICE_CACHE_TTL:
            return self.voices
        if self._voices_task is None or self._voices_task.done():
            self._voices_task = asyncio.ensure_future(self._load_voices())
        return await asyncio.shield(self._voices_task)

    async def _load_voices(self) -> List[Dict[str, Any]]:
        try:
            raw = await edge_tts.list_voices()
            voices = [{
                "name": v.get("ShortName"), "gender": v.get("Gender"), "locale": v.get("Locale"),
                "friendly_name": v.get("FriendlyName") or "",
                "personalities": (v.get("VoiceTag") or {}).get("VoicePersonalities") or [],
                "content_categories": (v.get("VoiceTag") or {}).get("ContentCategories") or [],
            } for v in raw]
            voices.sort(key=lambda v: f"{v['locale'] or ''}|{v['name'] or ''}")
            self.voices, self.voices_ts = voices, time.time()
            self.voice_names = {v["name"] for v in voices if v["name"]}
        except Exception as e:  # noqa: BLE001
            self.voices_failed_at = time.time()
            log.warning("could not fetch voice list: %s", e)
        return self.voices

    def warm_voices(self) -> None:
        stale = not self.voices or time.time() - self.voices_ts >= VOICE_CACHE_TTL
        if stale and time.time() - self.voices_failed_at >= VOICE_RETRY_SECS and \
                (self._voices_task is None or self._voices_task.done()):
            self._voices_task = asyncio.ensure_future(self._load_voices())

    def known_voices(self) -> Optional[set]:
        if not self.voice_names or time.time() - self.voices_ts >= VOICE_CACHE_TTL:
            return None
        return self.voice_names

    # -- throttle bookkeeping -----------------------------------------------
    def note_throttle(self) -> None:
        self.throttle_events += 1
        self.last_throttle_at = time.time()

    @property
    def throttled(self) -> bool:
        return bool(self.last_throttle_at) and time.time() - self.last_throttle_at < 60

    # -- synthesis -------------------------------------------------------------
    async def _attempt(self, text: str, p: Dict[str, str]) -> bytes:
        async with self.ws_slots:
            comm = edge_tts.Communicate(text, p["voice"], rate=p["rate"], volume=p["volume"], pitch=p["pitch"],
                                        connect_timeout=10, receive_timeout=60)
            buf = bytearray()

            async def run() -> None:
                async for chunk in comm.stream():
                    if chunk.get("type") == "audio" and chunk.get("data"):
                        buf.extend(chunk["data"])

            await asyncio.wait_for(run(), self.cfg.attempt_timeout)
        if not buf:
            raise Transient("Edge returned no audio")
        return bytes(buf)

    async def one_piece(self, text: str, p: Dict[str, str], retries: int, depth: int = 0) -> bytes:
        last: Optional[BaseException] = None
        bisectable = 0
        for attempt in range(max(1, retries)):
            try:
                return await self._attempt(text, p)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                kind = classify_error(e)
                if kind == "throttle":
                    self.note_throttle()
                    retry_after = min(90, 15 * max(1, min(6, self.throttle_events)))
                    raise Throttled(retry_after, f"Microsoft rejected the request ({type(e).__name__}: {e})")
                last = e
                if kind == "bisect":
                    bisectable += 1
                    if bisectable >= 2:
                        break
                if attempt + 1 < retries:
                    await asyncio.sleep(min(4.0, 0.5 * 2 ** attempt) + random.random() * 0.3)
        if last is not None and classify_error(last) == "bisect" and depth < BISECT_MAX_DEPTH \
                and utf8_len(text) >= BISECT_MIN_BYTES:
            a, b = bisect_text(text)
            if a and b:
                log.info("bisecting a %d-byte piece after %s", utf8_len(text), type(last).__name__)
                parts = []
                for sub in (a, b):
                    if is_speakable(sub):
                        parts.append(await self.one_piece(sub, p, max(1, retries - 1), depth + 1))
                if parts:
                    return b"".join(parts)
        raise Transient(f"TTS failed after {retries} attempts: {type(last).__name__}: {last}")

    def pieces(self, text: str, t: Tuning) -> List[str]:
        return split_pieces(text, t.piece_bytes)

    async def synthesize(self, p: Dict[str, str], t: Tuning) -> bytes:
        pieces = self.pieces(p["text"], t)
        if not pieces:
            raise HttpError(400, "Text contains no pronounceable characters (symbols/punctuation only)")
        if len(pieces) == 1:
            return await self.one_piece(pieces[0], p, t.retries)
        sem = asyncio.Semaphore(t.piece_parallelism)

        async def run(piece: str) -> bytes:
            async with sem:
                return await self.one_piece(piece, p, t.retries)

        tasks = [asyncio.ensure_future(run(x)) for x in pieces]
        try:
            return b"".join(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
CFG_KEY = web.AppKey("cfg", Config)
ENGINE_KEY = web.AppKey("engine", Engine)
STATS_KEY = web.AppKey("stats", Stats)
RID = web.RequestKey("rid", str) if hasattr(web, "RequestKey") else "rid"  # aiohttp >= 3.12
TUNING_KEYS = ["piece_bytes", "piece_parallelism", "retries", "cache_ttl", "output_format", "strict",
               "bypass_script_check"]


def _json(body: Dict[str, Any], status: int = 200, headers: Optional[Dict[str, str]] = None) -> web.Response:
    return web.Response(text=json.dumps(body, ensure_ascii=False), status=status,
                        content_type="application/json", headers=headers or {})


def _error(request: web.Request, message: str, status: int = 400, headers: Optional[Dict[str, str]] = None,
           **extra: Any) -> web.Response:
    return _json({"error": message, "status": status, "request_id": request[RID], **extra}, status, headers)


def _check_key(request: web.Request, cfg: Config) -> bool:
    if not cfg.api_key:
        return True
    supplied = request.headers.get("X-API-Key") or request.query.get("api_key") or ""
    if not supplied:
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            supplied = auth[7:]
    return hmac.compare_digest(supplied.strip().encode(), cfg.api_key.encode())


async def read_payload(request: web.Request) -> Optional[Dict[str, Any]]:
    if request.method != "POST":
        return dict(request.query)
    if (request.content_length or 0) > MAX_BODY_BYTES:
        raise HttpError(413, "Request body too large")
    body = bytearray()
    async for chunk in request.content.iter_chunked(65536):
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise HttpError(413, "Request body too large")
    raw = body.decode("utf-8", "replace")
    ctype = (request.content_type or "").lower()
    payload: Any = None
    if raw and ctype != "multipart/form-data":
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
    if payload is None and ctype == "application/x-www-form-urlencoded":
        payload = dict(parse_qsl(raw, keep_blank_values=True))
    if ctype == "text/plain" and raw and not isinstance(payload, dict):
        payload = {"text": raw}
    if not isinstance(payload, dict):
        return None
    for k in ["voice", "rate", "pitch", "volume", *TUNING_KEYS]:
        if k not in payload and k in request.query:
            payload[k] = request.query[k]
    return payload


def _filename(name: Any) -> str:
    f = re.sub(r"[^A-Za-z0-9._-]", "_", str(name or "speech.mp3"))[:80] or "speech.mp3"
    return f if f.lower().endswith(".mp3") else f + ".mp3"


def duration_ms(nbytes: int) -> int:
    return int(nbytes * 1000 / MP3_BYTES_PER_SEC)


def map_error(request: web.Request, stats: Stats, err: BaseException) -> web.Response:
    if isinstance(err, HttpError):
        stats.record(False, error=str(err))
        if err.status == 504:
            return _error(request, "Synthesis timed out; please retry", 504, {"X-Error-Kind": "transient"},
                          kind="transient")
        return _error(request, str(err), err.status)
    if isinstance(err, Throttled):
        stats.record(False, error=str(err))
        log.warning("[%s] throttled: %s", request[RID], err)
        return _error(request, str(err), 503, {"Retry-After": str(err.retry_after), "X-Error-Kind": "throttle"},
                      kind="throttle", retry_after=err.retry_after)
    if isinstance(err, (Transient, asyncio.TimeoutError)):
        msg = str(err) or "Synthesis timed out"
        stats.record(False, error=msg)
        log.warning("[%s] transient: %s", request[RID], msg)
        return _error(request, msg, 502, {"X-Error-Kind": "transient"}, kind="transient")
    log.exception("[%s] unexpected failure", request[RID], exc_info=err)
    stats.record(False, error=f"{type(err).__name__}: {err}")
    return _error(request, f"Internal error: {type(err).__name__}: {err}", 500)


class _Slot:
    """One of MAX_CONCURRENCY request slots; 503 'busy' (the bot hops to another engine) when full."""

    def __init__(self, request: web.Request):
        self.engine = request.app[ENGINE_KEY]
        self.cfg = request.app[CFG_KEY]

    def __enter__(self) -> "_Slot":
        if self.engine.active >= self.cfg.max_concurrency:
            raise _Busy()
        self.engine.active += 1
        return self

    def __exit__(self, *exc: Any) -> None:
        self.engine.active -= 1


class _Busy(Exception):
    pass


def _busy(request: web.Request) -> web.Response:
    request.app[STATS_KEY].rejected += 1
    n = request.app[CFG_KEY].max_concurrency
    return _error(request, f"Server busy: all {n} synthesis slots in use", 503, {"Retry-After": "2"})


async def _prepare(request: web.Request) -> Tuple[Optional[Dict[str, str]], Optional[Tuning], Optional[web.Response]]:
    cfg, engine = request.app[CFG_KEY], request.app[ENGINE_KEY]
    if edge_tts is None:
        return None, None, _error(request, "edge-tts is not installed on this server", 500)
    payload = await read_payload(request)
    if payload is None:
        return None, None, _error(request, 'Request body must be JSON: {"text": "..."}')
    params, error = validate_params(payload, cfg.max_text_length, cfg.default_voice, engine.known_voices())
    if error:
        return None, None, _error(request, error)
    tuning, error = apply_tuning(cfg, payload)
    if error:
        return None, None, _error(request, error)
    params["_download"] = "1" if _flag(payload.get("download")) else ""
    params["_filename"] = _filename(request.query.get("filename") or payload.get("filename"))
    return params, tuning, None


async def tts_route(request: web.Request) -> web.StreamResponse:
    cfg, engine, stats = request.app[CFG_KEY], request.app[ENGINE_KEY], request.app[STATS_KEY]
    try:
        with _Slot(request):
            params, tuning, err = await _prepare(request)
            if err is not None:
                return err
            started = time.monotonic()
            try:
                audio = await asyncio.wait_for(engine.synthesize(params, tuning), cfg.request_timeout)
            except asyncio.TimeoutError:
                return map_error(request, stats, HttpError(504, "Synthesis timed out"))
            except Exception as e:  # noqa: BLE001
                return map_error(request, stats, e)
            took = time.monotonic() - started
            stats.record(True, len(params["text"]), len(audio), took)
            dur = duration_ms(len(audio))
            log.info("[%s] TTS ok | voice=%s chars=%d bytes=%d dur=%.1fs took=%.2fs", request[RID],
                     params["voice"], len(params["text"]), len(audio), dur / 1000, took)
            disp = "attachment" if params["_download"] else "inline"
            return web.Response(body=audio, content_type="audio/mpeg", headers={
                "X-Output-Format": OUTPUT_FORMAT, "X-Duration-Ms": str(dur),
                "X-Char-Count": str(len(params["text"])), "X-Voice": params["voice"], "X-Cache": "MISS",
                "Content-Disposition": f'{disp}; filename="{params["_filename"]}"', "Cache-Control": "no-store",
            })
    except _Busy:
        return _busy(request)


async def tts_stream_route(request: web.Request) -> web.StreamResponse:
    """Pieces are voiced ahead (PIECE_PARALLELISM look-ahead) and written in order, so
    RAM holds at most a few pieces however long the text is.  The first piece is ready
    before HTTP 200 is sent, so an early failure is a real error status."""
    cfg, engine, stats = request.app[CFG_KEY], request.app[ENGINE_KEY], request.app[STATS_KEY]
    try:
        slot = _Slot(request).__enter__()
    except _Busy:
        return _busy(request)
    tasks: List[asyncio.Future] = []
    try:
        params, tuning, err = await _prepare(request)
        if err is not None:
            return err
        pieces = engine.pieces(params["text"], tuning)
        if not pieces:
            return _error(request, "Text contains no pronounceable characters (symbols/punctuation only)")
        started = time.monotonic()
        deadline = started + cfg.request_timeout
        sem = asyncio.Semaphore(tuning.piece_parallelism)

        async def run(piece: str) -> bytes:
            async with sem:
                return await engine.one_piece(piece, params, tuning.retries)

        ahead = max(1, tuning.piece_parallelism)
        tasks = [asyncio.ensure_future(run(x)) for x in pieces[:ahead]]
        try:
            first = await asyncio.wait_for(asyncio.shield(tasks[0]), max(1.0, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            return map_error(request, stats, HttpError(504, "Stream timed out"))
        except Exception as e:  # noqa: BLE001
            return map_error(request, stats, e)
        resp = web.StreamResponse(status=200, headers={
            "Content-Type": "audio/mpeg", "X-Output-Format": OUTPUT_FORMAT,
            "X-Char-Count": str(len(params["text"])), "X-Voice": params["voice"],
            "Cache-Control": "no-store", "X-Accel-Buffering": "no",
        })
        await resp.prepare(request)
        sent = 0
        completed = False
        failure = "client disconnected"
        try:
            await resp.write(first)
            sent += len(first)
            for i in range(1, len(pieces)):
                nxt = i + ahead - 1
                if nxt < len(pieces):
                    tasks.append(asyncio.ensure_future(run(pieces[nxt])))
                data = await asyncio.wait_for(asyncio.shield(tasks[i]), max(1.0, deadline - time.monotonic()))
                await resp.write(data)
                sent += len(data)
            await resp.write_eof()
            completed = True
        except Exception as e:  # noqa: BLE001 - headers are out: abort the body, do not fake success
            failure = f"{type(e).__name__}: {e}"
            if request.transport is not None:
                request.transport.close()
        finally:
            stats.record(completed, len(params["text"]), sent, time.monotonic() - started,
                         None if completed else failure)
            log.info("[%s] stream finished | bytes=%d complete=%s", request[RID], sent, completed)
        return resp
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        slot.__exit__(None, None, None)


def health_body(cfg: Config, engine: Engine) -> Dict[str, Any]:
    return {
        "status": "ok", "version": VERSION, "runtime": RUNTIME,
        "uptime_seconds": int(time.time() - engine.started),
        "max_text_length": cfg.max_text_length, "max_concurrency": cfg.max_concurrency,
        "active_jobs": engine.active, "free_slots": max(0, cfg.max_concurrency - engine.active), "queued": 0,
        "min_start_gap_ms": 0, "piece_bytes": cfg.piece_bytes, "piece_parallelism": cfg.piece_parallelism,
        "max_websockets": cfg.max_websockets, "throttled": engine.throttled,
        "throttle_events": engine.throttle_events,
        "last_throttle_ago_s": int(time.time() - engine.last_throttle_at) if engine.last_throttle_at else None,
        "error_kinds": ["throttle", "transient"], "auth_required": bool(cfg.api_key),
        "default_voice": cfg.default_voice, "rate_limit_per_minute": 0,
        "cache": {"enabled": False, "ttl_seconds": 0, "backend": "none"},
        "edge_tts_version": getattr(edge_tts, "__version__", None) if edge_tts else None,
        "capabilities": CAPABILITIES, "output_format": OUTPUT_FORMAT, "retries": cfg.retries,
        "tuning_limits": TUNING_LIMITS,
        "request_flags": ["strict", "bypass_script_check", "piece_bytes", "piece_parallelism", "output_format",
                          "retries", "cache_ttl"],
        "bisect": True, "memory_rss_mb": _rss_mb(),
    }


async def root(request: web.Request) -> web.Response:
    # 2 bytes: the bot pings this every few minutes to keep a Free instance awake.
    return web.Response(body=None if request.method == "HEAD" else b"OK", content_type="text/plain")


async def health(request: web.Request) -> web.Response:
    resp = _json(health_body(request.app[CFG_KEY], request.app[ENGINE_KEY]))
    if request.method == "HEAD":
        return web.Response(status=200, headers={"Content-Type": "application/json"})
    return resp


async def stats_route(request: web.Request) -> web.Response:
    engine = request.app[ENGINE_KEY]
    return _json({**request.app[STATS_KEY].snapshot(), "uptime_seconds": int(time.time() - engine.started),
                  "active_jobs": engine.active, "memory_rss_mb": _rss_mb(),
                  "cache": {"enabled": False, "backend": "none"}})


async def voices_route(request: web.Request) -> web.Response:
    q = {k: (request.query.get(k) or "").strip().lower() for k in ("locale", "lang", "gender", "q")}
    data = await request.app[ENGINE_KEY].get_voices()
    if q["locale"]:
        data = [v for v in data if (v["locale"] or "").lower() == q["locale"]]
    elif q["lang"]:
        data = [v for v in data if (v["locale"] or "").lower().startswith(q["lang"] + "-")]
    if q["gender"]:
        data = [v for v in data if (v["gender"] or "").lower() == q["gender"]]
    if q["q"]:
        data = [v for v in data if q["q"] in (v["name"] or "").lower() or q["q"] in v["friendly_name"].lower()]
    return _json({"count": len(data), "voices": data})


async def voice_locales_route(request: web.Request) -> web.Response:
    counts: Dict[str, int] = {}
    for v in await request.app[ENGINE_KEY].get_voices():
        k = v["locale"] or "unknown"
        counts[k] = counts.get(k, 0) + 1
    locales = [{"locale": k, "voices": counts[k]} for k in sorted(counts)]
    return _json({"count": len(locales), "locales": locales})


ROUTES = {
    "/": ({"GET", "HEAD"}, root, False),
    "/health": ({"GET", "HEAD"}, health, False),
    "/stats": ({"GET"}, stats_route, True),
    "/voices": ({"GET"}, voices_route, True),
    "/voices/locales": ({"GET"}, voice_locales_route, True),
    "/tts": ({"GET", "POST"}, tts_route, True),
    "/tts/stream": ({"GET", "POST"}, tts_stream_route, True),
}


async def dispatch(request: web.Request) -> web.StreamResponse:
    cfg = request.app[CFG_KEY]
    sid = request.headers.get("X-Request-ID", "")
    request[RID] = sid if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", sid) else uuid.uuid4().hex[:16]
    request.app[ENGINE_KEY].warm_voices()
    path = request.path.rstrip("/") or "/"
    try:
        if request.method == "OPTIONS" and cfg.cors:
            resp: web.StreamResponse = web.Response(status=204)
        elif path not in ROUTES:
            resp = _error(request, "Not found", 404)
        else:
            methods, handler, auth = ROUTES[path]
            if request.method not in methods:
                resp = _error(request, "Method not allowed", 405)
            elif auth and not _check_key(request, cfg):
                request.app[STATS_KEY].rejected += 1
                resp = _error(request, "Unauthorized: invalid or missing API key", 401)
            else:
                resp = await handler(request)
    except HttpError as e:
        resp = _error(request, str(e), e.status)
    except Exception:  # noqa: BLE001
        log.exception("[%s] unhandled error", request[RID])
        resp = _error(request, "Internal server error", 500)
    if not resp.prepared:
        resp.headers["X-Request-ID"] = request[RID]
        resp.headers["X-Server-Version"] = VERSION
        if cfg.cors:
            resp.headers["Access-Control-Allow-Origin"] = "*"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-API-Key, X-Request-ID, Authorization"
            resp.headers["Access-Control-Expose-Headers"] = (
                "X-Duration-Ms, X-Char-Count, X-Voice, X-Cache, X-Request-ID, X-Error-Kind, X-Output-Format, "
                "Retry-After, Content-Length")
    return resp


def create_app(cfg: Optional[Config] = None) -> web.Application:
    cfg = cfg or Config()
    app = web.Application(client_max_size=MAX_BODY_BYTES + 1024)
    app[CFG_KEY] = cfg
    app[ENGINE_KEY] = Engine(cfg)
    app[STATS_KEY] = Stats()
    app.router.add_route("*", "/{tail:.*}", dispatch)
    return app


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)  # no per-request access log spam
    cfg = Config()
    log.info("render_server %s on :%d | max_text %d | %d requests x %d pieces, %d websockets | auth %s",
             VERSION, cfg.port, cfg.max_text_length, cfg.max_concurrency, cfg.piece_parallelism,
             cfg.max_websockets, "on" if cfg.api_key else "off")
    web.run_app(create_app(cfg), host="0.0.0.0", port=cfg.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
