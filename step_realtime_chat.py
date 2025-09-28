#!/usr/bin/env python3
"""Realtime microphone chat client for Step Realtime API."""
import argparse
import asyncio
import base64
import json
import logging
import os
import signal
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import websockets
from dotenv import load_dotenv

API_URL = "wss://api.stepfun.com/v1/realtime"


@dataclass
class AudioRuntimeConfig:
    sample_rate: int = 16000
    block_ms: int = 100
    silence_threshold: float = 650.0  # average absolute magnitude threshold for int16 audio
    silence_duration_ms: int = 800

    @property
    def block_samples(self) -> int:
        return int(self.sample_rate * self.block_ms / 1000)

    @property
    def silence_blocks(self) -> int:
        blocks = max(1, int(self.silence_duration_ms / self.block_ms))
        return blocks


class MicrophoneStreamer:
    def __init__(self, config: AudioRuntimeConfig, loop: asyncio.AbstractEventLoop):
        self.config = config
        self.loop = loop
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=16)
        self.stream = sd.InputStream(
            samplerate=config.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=config.block_samples,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status):  # pylint: disable=unused-argument
        if status:
            logging.warning("Microphone stream status: %s", status)
        try:
            chunk = bytes(indata)
            self.loop.call_soon_threadsafe(self.queue.put_nowait, chunk)
        except asyncio.QueueFull:
            logging.warning("Dropping audio chunk because queue is full")

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()


class Speaker:
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        self.stream: Optional[sd.OutputStream] = None

    def open(self):
        if self.stream is not None:
            return
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
        )
        self.stream.start()

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    async def run(self):
        self.open()
        try:
            while True:
                packet = await self.queue.get()
                if packet is None:
                    break
                if not packet:
                    continue
                audio = np.frombuffer(packet, dtype=np.int16)
                if audio.size == 0:
                    continue
                self.stream.write(audio.reshape(-1, 1))
        finally:
            self.close()


class StepRealtimeClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        voice: Optional[str],
        instructions: str,
        server_vad: bool,
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.instructions = instructions
        self.server_vad = server_vad
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.pending_commit = False
        self.pending_response = False
        self.partial_transcript = ""
        self.partial_assistant_text = ""
        self.lock = asyncio.Lock()

    async def connect(self):
        logging.info("Connecting to Step realtime endpoint %s", API_URL)
        ws_url = f"{API_URL}?model={self.model}"
        self.ws = await websockets.connect(
            ws_url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=None,
            ping_interval=20,
            ping_timeout=20,
        )
        await self._send_session_update()

    async def close(self):
        if self.ws and not self.ws.closed:
            await self.ws.close()

    async def _send_json(self, payload: dict):
        message = json.dumps(payload, ensure_ascii=False)
        async with self.lock:
            if not self.ws:
                raise RuntimeError("WebSocket is not connected")
            await self.ws.send(message)

    async def _send_session_update(self):
        session_payload = {
            "modalities": ["text", "audio"],
            "model": self.model,
            "instructions": self.instructions,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
        }
        if self.voice:
            session_payload["voice"] = self.voice
        if self.server_vad:
            session_payload["turn_detection"] = {"type": "server_vad"}
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "session.update",
            "session": session_payload,
        }
        logging.info("Sending session.update event")
        await self._send_json(payload)

    async def send_audio_chunk(self, chunk: bytes):
        if not chunk:
            return
        encoded = base64.b64encode(chunk).decode("ascii")
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "input_audio_buffer.append",
            "audio": encoded,
        }
        await self._send_json(payload)

    async def commit_audio(self):
        if self.pending_commit:
            return
        self.pending_commit = True
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "input_audio_buffer.commit",
        }
        logging.info("Sending input_audio_buffer.commit")
        await self._send_json(payload)

    async def send_response_create(self):
        if self.pending_response:
            return
        self.pending_response = True
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "response.create",
        }
        logging.info("Requesting assistant response")
        await self._send_json(payload)

    async def cancel_response(self):
        payload = {
            "event_id": str(uuid.uuid4()),
            "type": "response.cancel",
        }
        logging.info("Cancelling in-flight response")
        await self._send_json(payload)

    async def listen(self, speaker: Speaker):
        assert self.ws is not None
        async for raw in self.ws:
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                logging.error("Failed to decode server message: %s", raw)
                continue
            event_type = event.get("type")
            if not event_type:
                logging.debug("Unknown event payload: %s", event)
                continue
            await self._handle_event(event_type, event, speaker)

    async def _handle_event(self, event_type: str, event: dict, speaker: Speaker):
        if event_type == "session.updated":
            logging.info("Session updated successfully")
            return
        if event_type == "error":
            logging.error("Server error: %s", event)
            self.pending_commit = False
            self.pending_response = False
            return
        if event_type == "input_audio_buffer.speech_started":
            logging.info("Server VAD detected speech start")
            return
        if event_type == "input_audio_buffer.speech_stopped":
            logging.info("Server VAD detected speech stop")
            return
        if event_type == "input_audio_buffer.committed":
            logging.info("Audio buffer committed on server, triggering response")
            self.pending_commit = False
            await self.send_response_create()
            return
        if event_type == "input_audio_buffer.cleared":
            logging.info("Input audio buffer cleared")
            return
        if event_type == "conversation.item.input_audio_transcription.completed":
            transcript = event.get("transcript")
            if transcript:
                logging.info("User transcript: %s", transcript)
            return
        if event_type == "response.audio.delta":
            delta = event.get("delta")
            if delta:
                speaker.queue.put_nowait(base64.b64decode(delta))
            return
        if event_type == "response.audio.done":
            speaker.queue.put_nowait(b"")
            logging.info("Audio stream finished")
            return
        if event_type == "response.audio_transcript.delta":
            delta = event.get("delta")
            if delta:
                self.partial_assistant_text += delta
                print(delta, end="", flush=True)
            return
        if event_type == "response.audio_transcript.done":
            logging.info("Assistant transcript: %s", self.partial_assistant_text.strip())
            self.partial_assistant_text = ""
            print()
            return
        if event_type == "response.content_part.added":
            part = event.get("part", {})
            part_type = part.get("type")
            if part_type == "text":
                text = part.get("text") or part.get("delta")
                if text:
                    self.partial_assistant_text += text
                    print(text, end="", flush=True)
            elif part_type == "audio":
                audio = part.get("audio", {})
                delta = audio.get("delta") or audio.get("data")
                if delta:
                    speaker.queue.put_nowait(base64.b64decode(delta))
            return
        if event_type == "response.content_part.done":
            if self.partial_assistant_text:
                print()
                logging.info("Assistant text: %s", self.partial_assistant_text.strip())
                self.partial_assistant_text = ""
            return
        if event_type == "response.output_item.done":
            logging.debug("Response item done: %s", event.get("item", {}).get("id"))
            return
        if event_type == "response.done":
            logging.info("Response completed")
            self.pending_response = False
            return
        logging.debug("Unhandled event %s: %s", event_type, event)


async def stream_microphone(client: StepRealtimeClient, mic: MicrophoneStreamer, config: AudioRuntimeConfig):
    mic.start()
    state = "idle"
    silence_blocks = 0
    try:
        while True:
            chunk = await mic.queue.get()
            await client.send_audio_chunk(chunk)
            audio = np.frombuffer(chunk, dtype=np.int16)
            if audio.size == 0:
                continue
            avg_level = float(np.mean(np.abs(audio)))
            speaking = avg_level >= config.silence_threshold

            if state == "idle" and speaking:
                state = "speaking"
                silence_blocks = 0
                logging.debug("Speech detected (avg=%0.2f)", avg_level)

            if state == "speaking":
                if speaking:
                    silence_blocks = 0
                else:
                    silence_blocks += 1
                    if silence_blocks >= config.silence_blocks:
                        await client.commit_audio()
                        state = "idle"
                        silence_blocks = 0
    except asyncio.CancelledError:
        logging.info("Microphone streamer cancelled")
    finally:
        mic.stop()


async def main():
    parser = argparse.ArgumentParser(description="Stream microphone audio to Step Realtime API and play responses")
    parser.add_argument("--env-file", default=Path.cwd() / ".env", help="Path to .env file containing STEP_API_KEY")
    parser.add_argument("--api-key", dest="api_key", default=None, help="Step API key; overrides value loaded from the .env file")
    parser.add_argument("--model", default="step-audio-2", help="Realtime capable model")
    parser.add_argument("--voice", default="qingchunshaonv", help="Assistant voice to request")
    parser.add_argument("--instructions", default="You are a helpful Step assistant. Please reply in the default female voice when speaking.", help="System instructions for the assistant")
    parser.add_argument("--no-server-vad", action="store_true", help="Disable server side VAD (requires manual commit)")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Microphone sample rate")
    parser.add_argument("--block-ms", type=int, default=100, help="Capture block size in milliseconds")
    parser.add_argument("--silence-threshold", type=float, default=650.0, help="Average absolute amplitude threshold for silence detection")
    parser.add_argument("--silence-duration", type=int, default=800, help="Silence duration in ms before committing audio")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    args = parser.parse_args()
    env_path = Path(args.env_file) if args.env_file else None
    env_loaded = False
    if env_path:
        env_loaded = load_dotenv(dotenv_path=env_path)

    api_key = args.api_key or os.getenv("STEP_API_KEY")

    if not api_key:
        parser.error("API key is required. Populate STEP_API_KEY in the .env file or pass --api-key.")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s: %(message)s",
    )

    if env_path and not env_loaded:
        logging.warning("Could not load .env file from %s", env_path)
    elif env_path and env_loaded:
        logging.debug("Loaded environment variables from %s", env_path)

    loop = asyncio.get_running_loop()
    config = AudioRuntimeConfig(
        sample_rate=args.sample_rate,
        block_ms=args.block_ms,
        silence_threshold=args.silence_threshold,
        silence_duration_ms=args.silence_duration,
    )

    mic = MicrophoneStreamer(config, loop)
    speaker = Speaker(sample_rate=args.sample_rate)
    client = StepRealtimeClient(
        api_key=api_key,
        model=args.model,
        voice=args.voice,
        instructions=args.instructions,
        server_vad=not args.no_server_vad,
    )

    async def shutdown():
        logging.info("Shutting down")
        await client.close()
        speaker.queue.put_nowait(None)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(shutdown()))

    await client.connect()

    tasks = [
        asyncio.create_task(client.listen(speaker), name="listener"),
        asyncio.create_task(stream_microphone(client, mic, config), name="mic"),
        asyncio.create_task(speaker.run(), name="speaker"),
    ]

    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await shutdown()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
