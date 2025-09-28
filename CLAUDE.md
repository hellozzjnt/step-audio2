# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a real-time voice chat application that integrates with the Step AI API, providing both CLI and web interfaces for voice conversations with AI models.

## Architecture

**CLI Client (`step_realtime_chat.py`)**: Direct WebSocket connection to Step API with microphone streaming and local audio playback. Uses silence detection for automatic audio commit.

**Web Interface (`web/server.py` + `web/static/`)**: FastAPI server that proxies browser WebSocket connections to Step API. Handles audio resampling and provides a modern Chinese-language UI.

## Essential Commands

```bash
# Install dependencies (no requirements.txt - use manual install)
pip install fastapi websockets sounddevice numpy python-dotenv uvicorn

# Run CLI client
python step_realtime_chat.py

# Start web server (opens http://localhost:8000)
uvicorn web.server:app --reload

# Syntax validation before commits
python -m compileall step_realtime_chat.py web/server.py
```

## Key Technical Details

**Audio Processing**: PCM16 format, 16kHz sample rate, configurable silence detection (default 650.0 threshold, 800ms duration)

**WebSocket Events**: Follows Step API event model - session.update, input_audio_buffer.*, response.* events

**Authentication**: Bearer token via STEP_API_KEY in .env file

**Models**: Supports step-audio-2, step-audio-2-mini, step-1o-audio with configurable voices

## Development Guidelines

**Code Style**: PEP 8 with 4-space indentation, snake_case for Python. Frontend uses ES modules with BEM-style CSS classes.

**Testing**: Manual verification required - test both CLI and web UI against Step API before merging.

**Security**: Never commit .env file or hardcode API keys. Use environment variables exclusively.

**Async Patterns**: Explicit asyncio usage with proper task cancellation and cleanup in shutdown handlers.