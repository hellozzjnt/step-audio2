#!/usr/bin/env python3
"""FastAPI server providing a web-based realtime Step chat client."""
import asyncio
import base64
import json
import logging
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

API_URL = "wss://api.stepfun.com/v1/realtime"
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)

API_KEY = os.getenv("STEP_API_KEY")
DEFAULT_MODEL = "step-audio-2"
DEFAULT_VOICE = "qingchunshaonv"
DEFAULT_SPEECH_RATE = 1.0
DEFAULT_INSTRUCTIONS = (
    "You are a helpful Step assistant. Please keep responses concise and friendly."
)
VOICES_URL = os.getenv("STEP_VOICE_LIST_URL", "https://api.stepfun.com/v1/voices")
VOICE_CACHE_TTL = int(os.getenv("STEP_VOICE_CACHE_TTL", "600"))
VOICE_GROUP_ORDER = ["female", "male", "child", "elder"]
VOICE_GROUP_LABELS = {
    "female": "女声",
    "male": "男声",
    "child": "儿童音色",
    "elder": "长者音色",
}

app = FastAPI(title="Step Realtime Web Client")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


VOICE_CACHE: Dict[str, Any] = {"timestamp": 0.0, "groups": None}
VOICE_CACHE_LOCK = asyncio.Lock()


def resample_to_16k(pcm16: bytes, source_rate: int) -> bytes:
    """Resample signed PCM16 audio to 16 kHz."""
    if source_rate <= 0:
        return b""
    if source_rate == 16000:
        return pcm16
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        return b""
    duration = audio.size / float(source_rate)
    target_len = max(1, int(duration * 16000))
    src_positions = np.linspace(0, audio.size, num=target_len, endpoint=False)
    resampled = np.interp(src_positions, np.arange(audio.size), audio)
    resampled = np.clip(resampled, -1.0, 1.0)
    pcm = (resampled * 32767.0).astype(np.int16)
    return pcm.tobytes()


def _normalize_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return str(value)
    return str(value).strip()


def _extract_voice_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("voices", "data", "items", "list", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def _voice_summary(entry: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any], str, str, str]]:
    metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
    voice_id = _normalize_str(
        entry.get("voice")
        or entry.get("voice_id")
        or entry.get("id")
        or metadata.get("voice")
        or metadata.get("voice_id")
    )
    if not voice_id:
        return None

    display_name = _normalize_str(
        entry.get("display_name")
        or entry.get("name")
        or metadata.get("name")
        or metadata.get("display_name")
        or voice_id
    )
    gender = _normalize_str(entry.get("gender") or metadata.get("gender"))
    age_group = _normalize_str(
        entry.get("age")
        or entry.get("age_group")
        or metadata.get("age")
        or metadata.get("age_group")
    )
    category = _normalize_str(entry.get("category") or metadata.get("category"))
    style = _normalize_str(entry.get("style") or metadata.get("style"))
    locale = _normalize_str(entry.get("locale") or metadata.get("locale") or entry.get("language"))

    raw_tags = entry.get("tags") or metadata.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [raw_tags]
    elif isinstance(raw_tags, list):
        tags = [_normalize_str(tag) for tag in raw_tags if tag]
    else:
        tags = []

    descriptor_parts = [
        voice_id,
        display_name,
        gender,
        age_group,
        category,
        style,
        _normalize_str(entry.get("description") or metadata.get("description")),
        " ".join(tags),
    ]
    descriptor = " ".join(part for part in descriptor_parts if part)

    summary = {
        "id": voice_id,
        "name": display_name,
        "locale": locale or None,
        "style": style or None,
    }
    return voice_id, summary, descriptor.lower(), gender.lower(), age_group.lower()


def _classify_voice(descriptor: str, gender: str, age_group: str, counts: Dict[str, int]) -> str:
    tokens_child = (
        "child",
        "kid",
        "children",
        "少年",
        "小孩",
        "童",
        "teen",
        "youth",
        "少儿",
        "儿童",
        "校园",
        "卡通",
        "女孩",
        "男孩",
    )
    tokens_elder = (
        "elder",
        "senior",
        "old",
        "grand",
        "长者",
        "老",
        "爷",
        "奶",
        "叔",
        "伯",
        "阿姨",
    )
    tokens_female = (
        "female",
        "woman",
        "girl",
        "女",
        "nv",
        "nü",
        "nue",
        "熟女",
        "小姐",
        "女声",
        "女神",
    )
    tokens_male = (
        "male",
        "man",
        "boy",
        "男",
        "nan",
        "绅士",
        "男声",
        "先生",
    )

    def _contains(tokens: Tuple[str, ...]) -> bool:
        return any(token in descriptor for token in tokens)

    if _contains(tokens_child) or age_group in {"child", "kid", "teen"}:
        return "child"
    if _contains(tokens_elder) or age_group in {"elder", "senior", "old"}:
        return "elder"
    if gender in {"female", "f"} or _contains(tokens_female):
        return "female"
    if gender in {"male", "m"} or _contains(tokens_male):
        return "male"

    preferred = min(("female", "male"), key=lambda key: counts.get(key, 0))
    return preferred


def _categorize_voices(items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {key: [] for key in VOICE_GROUP_ORDER}
    counts = {key: 0 for key in VOICE_GROUP_ORDER}
    seen_ids = set()

    for entry in items:
        parsed = _voice_summary(entry)
        if not parsed:
            continue
        voice_id, summary, descriptor, gender, age_group = parsed
        if voice_id in seen_ids:
            continue
        group = _classify_voice(descriptor, gender, age_group, counts)
        if group not in grouped:
            group = min(grouped.keys(), key=lambda key: counts.get(key, 0))
        if counts[group] >= 10:
            continue
        grouped[group].append(summary)
        counts[group] += 1
        seen_ids.add(voice_id)
        if all(counts[key] >= 10 for key in VOICE_GROUP_ORDER):
            break

    return grouped


async def _fetch_voice_catalog() -> Dict[str, Any]:
    def _request() -> Dict[str, Any]:
        req = urllib.request.Request(
            VOICES_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            data = response.read()
        return json.loads(data.decode("utf-8"))

    try:
        return await asyncio.to_thread(_request)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Step voice API returned {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Step voice API: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Failed to decode Step voice API response") from exc


async def get_voice_groups() -> Tuple[Dict[str, List[Dict[str, Any]]], float]:
    now = time.time()
    async with VOICE_CACHE_LOCK:
        cache_groups = VOICE_CACHE.get("groups")
        cache_ts = VOICE_CACHE.get("timestamp", 0.0)
        if cache_groups and (now - cache_ts) < VOICE_CACHE_TTL:
            return cache_groups, cache_ts

    payload = await _fetch_voice_catalog()
    items = _extract_voice_items(payload)
    grouped = _categorize_voices(items)
    refreshed_at = time.time()

    async with VOICE_CACHE_LOCK:
        VOICE_CACHE["groups"] = grouped
        VOICE_CACHE["timestamp"] = refreshed_at

    return grouped, refreshed_at


class StepBridge:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.lock = asyncio.Lock()
        self.config: Dict[str, Any] = {
            "model": DEFAULT_MODEL,
            "voice": DEFAULT_VOICE,
            "instructions": DEFAULT_INSTRUCTIONS,
            "server_vad": True,
            "speech_rate": DEFAULT_SPEECH_RATE,
        }
        self.pending_response = False

    async def connect(self):
        logging.info("Connecting to Step realtime endpoint")
        ws_url = f"{API_URL}?model={self.config['model']}"
        self.ws = await websockets.connect(
            ws_url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=None,
            ping_interval=20,
            ping_timeout=20,
        )
        await self.send_session_update()

    async def close(self):
        if not self.ws:
            return
        try:
            await self.ws.close()
        finally:
            self.ws = None

    async def send(self, payload: Dict[str, Any]):
        message = json.dumps(payload, ensure_ascii=False)
        async with self.lock:
            if not self.ws:
                raise RuntimeError("Step websocket not connected")
            await self.ws.send(message)

    async def update_config(self, *, model: Optional[str], voice: Optional[str], instructions: Optional[str], server_vad: Optional[bool], speech_rate: Optional[float]):
        if model:
            self.config["model"] = model
        if voice:
            self.config["voice"] = voice
        if instructions:
            self.config["instructions"] = instructions
        if server_vad is not None:
            self.config["server_vad"] = server_vad
        if speech_rate is not None:
            try:
                self.config["speech_rate"] = max(0.5, min(2.0, float(speech_rate)))
            except (TypeError, ValueError):
                logging.warning("Invalid speech rate provided: %s", speech_rate)
        await self.send_session_update()

    async def send_session_update(self):
        session_payload: Dict[str, Any] = {
            "modalities": ["text", "audio"],
            "model": self.config["model"],
            "instructions": self.config["instructions"],
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
        }
        if self.config.get("voice"):
            session_payload["voice"] = self.config["voice"]
        if self.config.get("server_vad"):
            session_payload["turn_detection"] = {"type": "server_vad"}
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "session.update",
            "session": session_payload,
        }
        logging.info(
            "Sending session.update with model=%s voice=%s rate=%s",
            session_payload["model"],
            session_payload.get("voice", "default"),
            self.config.get("speech_rate", DEFAULT_SPEECH_RATE),
        )
        await self.send(payload)

    async def send_audio_chunk(self, chunk: bytes, sample_rate: int):
        if not chunk:
            return
        pcm16 = resample_to_16k(chunk, sample_rate)
        if not pcm16:
            return
        encoded = base64.b64encode(pcm16).decode("ascii")
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "input_audio_buffer.append",
            "audio": encoded,
        }
        await self.send(payload)

    async def commit_audio(self):
        if self.config.get("server_vad"):
            logging.debug("Skipping manual commit because server VAD is enabled")
            return
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "input_audio_buffer.commit",
        }
        logging.info("Submitting audio buffer for inference")
        await self.send(payload)

    async def request_response(self):
        if self.pending_response:
            return
        self.pending_response = True
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "response.create",
        }
        logging.info("Requesting assistant response")
        await self.send(payload)

    async def cancel_response(self):
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "response.cancel",
        }
        logging.info("Cancelling assistant response")
        await self.send(payload)

    async def send_user_text(self, text: str):
        if not text:
            return
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": text},
                ],
            },
        }
        await self.send(payload)
        await self.request_response()


async def step_to_client(bridge: StepBridge, client: WebSocket):
    assert bridge.ws is not None
    try:
        async for raw in bridge.ws:
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                logging.error("Failed to parse Step event: %s", raw)
                continue
            event_type = event.get("type")
            if event_type == "input_audio_buffer.committed":
                await bridge.request_response()
            if event_type == "response.done":
                bridge.pending_response = False
            if event_type == "error":
                logging.error("Step API returned error event: %s", json.dumps(event, ensure_ascii=False))
            try:
                await client.send_json({"type": "step_event", "event": event})
            except WebSocketDisconnect:
                break
    except websockets.exceptions.ConnectionClosed as exc:
        logging.info("Step connection closed: %s", exc)
    finally:
        await bridge.close()


async def client_to_step(bridge: StepBridge, client: WebSocket):
    while True:
        message = await client.receive_text()
        data = json.loads(message)
        msg_type = data.get("type")
        if msg_type == "config":
            await bridge.update_config(
                model=data.get("model"),
                voice=data.get("voice"),
                instructions=data.get("instructions"),
                server_vad=data.get("server_vad"),
                speech_rate=data.get("speech_rate"),
            )
            await client.send_json({"type": "ack", "message": "Session updated"})
        elif msg_type == "audio_chunk":
            chunk = base64.b64decode(data.get("data", ""))
            sample_rate = int(data.get("sample_rate") or 16000)
            await bridge.send_audio_chunk(chunk, sample_rate)
        elif msg_type == "commit":
            await bridge.commit_audio()
        elif msg_type == "cancel":
            await bridge.cancel_response()
        elif msg_type == "text_message":
            await bridge.send_user_text(data.get("text", ""))
        else:
            logging.warning("Unknown client message type: %s", msg_type)


@app.get("/health")
async def health() -> PlainTextResponse:
    if not API_KEY:
        return PlainTextResponse("missing STEP_API_KEY", status_code=500)
    return PlainTextResponse("ok")


@app.get("/api/voices")
async def list_voices() -> Dict[str, Any]:
    if not API_KEY:
        raise HTTPException(status_code=500, detail="Server missing STEP_API_KEY")
    try:
        groups, refreshed_at = await get_voice_groups()
    except RuntimeError as exc:
        logging.exception("Failed to load Step voice catalog: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    result_groups = []
    for key in VOICE_GROUP_ORDER:
        result_groups.append(
            {
                "id": key,
                "label": VOICE_GROUP_LABELS.get(key, key.title()),
                "voices": groups.get(key, []),
            }
        )

    return {
        "groups": result_groups,
        "refreshed_at": int(refreshed_at),
        "expires_in": max(0, VOICE_CACHE_TTL - int(time.time() - refreshed_at)),
        "source": VOICES_URL,
    }


@app.get("/")
async def index() -> HTMLResponse:
    html = (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    if not API_KEY:
        await websocket.send_json({"type": "error", "message": "Server missing STEP_API_KEY"})
        await websocket.close(code=1011)
        return
    bridge = StepBridge(API_KEY)
    try:
        await bridge.connect()
    except Exception as exc:  # pylint: disable=broad-except
        logging.exception("Failed to connect to Step realtime API: %s", exc)
        await websocket.send_json({"type": "error", "message": "Failed to connect to Step API"})
        await websocket.close(code=1011)
        return

    consumer = asyncio.create_task(step_to_client(bridge, websocket))
    producer = asyncio.create_task(client_to_step(bridge, websocket))
    await websocket.send_json({"type": "ready"})

    try:
        done, pending = await asyncio.wait(
            {consumer, producer},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            if task.exception():
                raise task.exception()
    except WebSocketDisconnect:
        logging.info("Client disconnected")
    finally:
        await bridge.close()
