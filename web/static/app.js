(() => {
    const DEFAULT_VOICE = 'qingchunshaonv';
    const els = {
        status: document.getElementById('connectionStatus'),
        conversation: document.getElementById('conversation'),
        emptyState: document.getElementById('emptyState'),
        recordButton: document.getElementById('recordButton'),
        recorderStatus: document.getElementById('recorderStatus'),
        levelBar: document.getElementById('levelBar'),
        applyConfig: document.getElementById('applyConfig'),
        modelSelect: document.getElementById('modelSelect'),
        voiceSelect: document.getElementById('voiceSelect'),
        speechRateRange: document.getElementById('speechRateRange'),
        speechRateValue: document.getElementById('speechRateValue'),
        instructionInput: document.getElementById('instructionInput'),
        serverVadToggle: document.getElementById('serverVadToggle'),
        textInput: document.getElementById('textInput'),
        sendTextButton: document.getElementById('sendTextButton'),
    };

    const state = {
        ws: null,
        reconnectTimer: null,
        recorder: null,
        pendingAssistantEl: null,
        assistantBuffer: '',
        audioPlayer: null,
        speechRate: parseFloat(document.getElementById('speechRateRange')?.value || '1.0') || 1.0,
        selectedVoice: (document.getElementById('voiceSelect')?.value || DEFAULT_VOICE) || DEFAULT_VOICE,
    };

    class PCMPlayer {
        constructor() {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            this.context = new AudioCtx();
            this.nextTime = this.context.currentTime;
            this.activeSources = new Set();
        }

        async ensureRunning() {
            if (this.context.state === 'suspended') {
                await this.context.resume();
            }
        }

        enqueue(base64Chunk) {
            if (!base64Chunk) return;
            const binary = atob(base64Chunk);
            const len = binary.length / 2;
            const int16 = new Int16Array(len);
            for (let i = 0; i < len; i++) {
                int16[i] = binary.charCodeAt(i * 2) | (binary.charCodeAt(i * 2 + 1) << 8);
            }
            const audioBuffer = this.context.createBuffer(1, int16.length, 16000);
            const channel = audioBuffer.getChannelData(0);
            for (let i = 0; i < int16.length; i++) {
                channel[i] = int16[i] / 32768;
            }
            const source = this.context.createBufferSource();
            source.buffer = audioBuffer;
            const playbackRate = Math.max(0.5, Math.min(2, state.speechRate || 1));
            source.playbackRate.value = playbackRate;
            source.connect(this.context.destination);
            const startTime = Math.max(this.nextTime, this.context.currentTime + 0.05);
            source.start(startTime);
            this.activeSources.add(source);
            source.onended = () => {
                this.activeSources.delete(source);
            };
            this.nextTime = startTime + audioBuffer.duration / playbackRate;
        }

        resetQueue() {
            this.nextTime = this.context.currentTime;
        }

        flush() {
            this.activeSources.forEach((source) => {
                try {
                    source.stop();
                } catch (err) {
                    console.warn('Failed to stop audio source', err);
                }
            });
            this.activeSources.clear();
            this.resetQueue();
        }
    }

    class Recorder {
        constructor(onChunk) {
            this.onChunk = onChunk;
            this.mediaStream = null;
            this.audioContext = null;
            this.processor = null;
            this.analyserGain = null;
            this.sampleRate = 16000;
        }

        async start() {
            if (this.mediaStream) return;
            this.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            this.audioContext = new AudioCtx();
            this.sampleRate = this.audioContext.sampleRate;
            await this.audioContext.audioWorklet?.addModule?.('/static/worklet.js').catch(() => null);
            const source = this.audioContext.createMediaStreamSource(this.mediaStream);
            const processor = this.audioContext.createScriptProcessor(4096, 1, 1);
            const zeroGain = this.audioContext.createGain();
            zeroGain.gain.value = 0;
            source.connect(processor);
            processor.connect(zeroGain);
            zeroGain.connect(this.audioContext.destination);
            processor.onaudioprocess = (event) => {
                const input = event.inputBuffer.getChannelData(0);
                const pcm = float32ToInt16(input);
                const avg = computeRMS(input);
                updateLevel(avg);
                this.onChunk(pcm.buffer, this.sampleRate);
            };
            this.processor = processor;
        }

        stop() {
            if (!this.mediaStream) return;
            this.processor?.disconnect();
            this.analyserGain?.disconnect();
            this.mediaStream.getTracks().forEach((track) => track.stop());
            this.audioContext?.close();
            this.mediaStream = null;
            this.processor = null;
        }
    }

    function float32ToInt16(floatBuf) {
        const output = new Int16Array(floatBuf.length);
        for (let i = 0; i < floatBuf.length; i++) {
            const s = Math.max(-1, Math.min(1, floatBuf[i]));
            output[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        return output;
    }

    function computeRMS(floatBuf) {
        let sum = 0;
        for (let i = 0; i < floatBuf.length; i++) {
            sum += floatBuf[i] * floatBuf[i];
        }
        return Math.sqrt(sum / floatBuf.length);
    }

    function updateLevel(rms) {
        const clamped = Math.min(1, rms * 8);
        const width = Math.max(6, Math.floor(clamped * 100));
        els.levelBar.style.width = `${width}%`;
    }

    function addMessage(role, text, isStreaming = false) {
        if (els.emptyState) {
            els.emptyState.remove();
            els.emptyState = null;
        }
        const el = document.createElement('div');
        el.className = `message ${role}${isStreaming ? ' streaming' : ''}`;
        const meta = document.createElement('span');
        meta.className = 'meta';
        meta.textContent = role === 'user' ? '用户' : 'AI 助手';
        const body = document.createElement('div');
        body.className = 'body';
        body.textContent = text;
        el.appendChild(meta);
        el.appendChild(body);
        els.conversation.appendChild(el);
        els.conversation.scrollTo({ top: els.conversation.scrollHeight, behavior: 'smooth' });
        return el;
    }

    function updateAssistantMessage(delta, isFinal = false) {
        if (!state.pendingAssistantEl) {
            state.pendingAssistantEl = addMessage('assistant', delta || '…', true);
        } else {
            state.pendingAssistantEl.querySelector('.body').textContent = delta;
        }
        if (isFinal && state.pendingAssistantEl) {
            state.pendingAssistantEl.classList.remove('streaming');
            state.pendingAssistantEl = null;
            state.assistantBuffer = '';
        }
    }

    function setStatus(text, tone = 'info') {
        els.status.textContent = text;
        if (tone === 'error') {
            els.status.style.color = 'var(--danger)';
        } else if (tone === 'success') {
            els.status.style.color = 'var(--success)';
        } else {
            els.status.style.color = 'var(--text-muted)';
        }
    }

    function send(message) {
        if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
        state.ws.send(JSON.stringify(message));
    }

    function applyConfiguration() {
        const speechRate = parseFloat(els.speechRateRange?.value || state.speechRate || '1.0');
        state.speechRate = speechRate;
        updateSpeechRateDisplay(speechRate);
        const voiceValue = els.voiceSelect?.value || state.selectedVoice || DEFAULT_VOICE;
        state.selectedVoice = voiceValue;
        const payload = {
            type: 'config',
            model: els.modelSelect.value,
            voice: voiceValue,
            instructions: els.instructionInput.value,
            server_vad: els.serverVadToggle.checked,
            speech_rate: speechRate,
        };
        send(payload);
        setStatus('已发送配置更新', 'info');
    }

    function setupRecorder() {
        if (state.recorder) return;
        state.recorder = new Recorder((buffer, sampleRate) => {
            const chunk = new Uint8Array(buffer);
            const binary = String.fromCharCode(...chunk);
            const base64 = btoa(binary);
            send({ type: 'audio_chunk', data: base64, sample_rate: sampleRate });
        });
    }

    async function startRecording() {
        setupRecorder();
        if (!state.recorder) return;
        state.audioPlayer?.flush();
        els.recordButton.disabled = true;
        els.recordButton.textContent = '准备中…';
        try {
            await state.recorder.start();
            els.recordButton.textContent = '停止录音';
            els.recordButton.classList.add('active');
            els.recordButton.disabled = false;
            els.recorderStatus.textContent = '录音中…';
            await state.audioPlayer?.ensureRunning();
        } catch (err) {
            console.error(err);
            setStatus('麦克风访问失败，请检查权限设置', 'error');
            els.recordButton.textContent = '开始录音';
            els.recordButton.disabled = false;
        }
    }

    function stopRecording(commit = true) {
        if (!state.recorder || !state.recorder.mediaStream) return;
        state.recorder.stop();
        els.recordButton.textContent = '开始录音';
        els.recordButton.classList.remove('active');
        els.recorderStatus.textContent = '麦克风已静止';
        updateLevel(0);
        if (commit && !els.serverVadToggle.checked) {
            send({ type: 'commit' });
        } else if (commit) {
            setStatus('已开启服务端 VAD，无需手动提交', 'info');
        }
    }

    function handleStepEvent(event) {
        const type = event.type;
        if (type === 'session.updated') {
            setStatus('会话已配置完成', 'success');
            return;
        }
        if (type === 'input_audio_buffer.speech_started') {
            state.audioPlayer?.flush();
            els.recorderStatus.textContent = '检测到语音输入…';
            return;
        }
        if (type === 'input_audio_buffer.speech_stopped') {
            els.recorderStatus.textContent = '静音检测中…';
            return;
        }
        if (type === 'response.created' || type === 'response.started' || type === 'response.canceled' || type === 'response.cancelled') {
            state.audioPlayer?.flush();
            return;
        }
        if (type === 'conversation.item.input_audio_transcription.completed') {
            const transcript = event.transcript || '';
            if (transcript) {
                addMessage('user', transcript);
            }
            return;
        }
        if (type === 'response.audio_transcript.delta') {
            state.assistantBuffer += event.delta || '';
            updateAssistantMessage(state.assistantBuffer, false);
            return;
        }
        if (type === 'response.audio_transcript.done') {
            updateAssistantMessage(state.assistantBuffer, true);
            return;
        }
        if (type === 'response.content_part.added') {
            const part = event.part || {};
            if (part.type === 'text') {
                state.assistantBuffer += part.text || part.delta || '';
                updateAssistantMessage(state.assistantBuffer, false);
            }
            if (part.type === 'audio' && part.audio) {
                state.audioPlayer.enqueue(part.audio.delta || part.audio.data || '');
            }
            return;
        }
        if (type === 'response.content_part.done') {
            updateAssistantMessage(state.assistantBuffer, true);
            return;
        }
        if (type === 'response.audio.delta') {
            state.audioPlayer.enqueue(event.delta || '');
            return;
        }
        if (type === 'response.audio.done') {
            state.audioPlayer.resetQueue();
            return;
        }
        if (type === 'error') {
            console.error('Step API error', event);
            const details = event?.error?.message || event?.message || event?.error?.code || '';
            const suffix = details ? `：${details}` : '';
            setStatus(`Step API 返回错误${suffix}`, 'error');
            return;
        }
        if (type === 'response.done') {
            state.assistantBuffer = '';
            return;
        }
    }

    function updateSpeechRateDisplay(rate) {
        const clamped = Math.min(Math.max(rate, 0.5), 2);
        if (els.speechRateValue) {
            els.speechRateValue.textContent = `${clamped.toFixed(2).replace(/\.00$/, '')}×`;
        }
    }

    function createOption(value, label) {
        const option = document.createElement('option');
        option.value = value;
        option.textContent = label;
        return option;
    }

    function populateVoiceOptions(payload) {
        const select = els.voiceSelect;
        if (!select) return;
        const previousValue = select.value || state.selectedVoice || DEFAULT_VOICE;
        select.innerHTML = '';

        if (!payload?.groups?.length) {
            select.appendChild(createOption('qingchunshaonv', '青春少女 · 女声 (qingchunshaonv)'));
            select.appendChild(createOption('wenrounansheng', '温柔磁性 · 男声 (wenrounansheng)'));
            select.value = previousValue || DEFAULT_VOICE;
            state.selectedVoice = select.value;
            return;
        }

        payload.groups.forEach((group) => {
            if (!Array.isArray(group.voices) || group.voices.length === 0) return;
            const optgroup = document.createElement('optgroup');
            optgroup.label = group.label;
            group.voices.forEach((voice) => {
                const pieces = [voice.name || voice.id];
                if (voice.locale) {
                    pieces.push(voice.locale);
                }
                if (voice.style) {
                    pieces.push(voice.style);
                }
                const option = createOption(voice.id, pieces.join(' · '));
                optgroup.appendChild(option);
            });
            select.appendChild(optgroup);
        });

        if (!select.querySelector('option')) {
            select.appendChild(createOption('qingchunshaonv', '青春少女 · 女声 (qingchunshaonv)'));
            select.appendChild(createOption('wenrounansheng', '温柔磁性 · 男声 (wenrounansheng)'));
        }

        const validVoices = Array.from(select.querySelectorAll('option')).map((opt) => opt.value);
        if (validVoices.includes(previousValue)) {
            select.value = previousValue;
        } else if (validVoices.includes(DEFAULT_VOICE)) {
            select.value = DEFAULT_VOICE;
        } else if (validVoices.length > 0) {
            select.value = validVoices[0];
        }
        state.selectedVoice = select.value;

        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            applyConfiguration();
        }
    }

    async function loadVoices() {
        try {
            const response = await fetch('/api/voices');
            if (!response.ok) {
                throw new Error(`Failed to load voices: ${response.status}`);
            }
            const data = await response.json();
            populateVoiceOptions(data);
        } catch (err) {
            console.error('Failed to fetch voices', err);
            populateVoiceOptions(null);
            setStatus('音色列表加载失败，已使用默认音色', 'error');
        }
    }

    function setupWebSocket() {
        if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
            return;
        }
        const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
        const url = `${protocol}://${window.location.host}/ws`;
        state.ws = new WebSocket(url);
        setStatus('正在连接服务器…');

        state.ws.onopen = () => {
            setStatus('已连接，等待配置', 'success');
            applyConfiguration();
        };

        state.ws.onmessage = async (event) => {
            try {
                const data = JSON.parse(event.data);
                if (data.type === 'ready') {
                    setStatus('服务器已准备就绪', 'success');
                    return;
                }
                if (data.type === 'ack') {
                    setStatus(data.message || '配置成功', 'success');
                    return;
                }
                if (data.type === 'error') {
                    setStatus(data.message || '服务器错误', 'error');
                    return;
                }
                if (data.type === 'step_event') {
                    handleStepEvent(data.event || {});
                }
            } catch (err) {
                console.error('Failed to parse message', err, event.data);
            }
        };

        state.ws.onclose = () => {
            setStatus('连接已断开，正在重试…', 'error');
            stopRecording(false);
            state.reconnectTimer = setTimeout(() => {
                setupWebSocket();
            }, 2500);
        };
    }

    function sendTextMessage() {
        const text = els.textInput.value.trim();
        if (!text) return;
        send({ type: 'text_message', text });
        addMessage('user', text);
        els.textInput.value = '';
    }

    function init() {
        state.audioPlayer = new PCMPlayer();
        setupWebSocket();
        updateSpeechRateDisplay(state.speechRate);

        els.applyConfig.addEventListener('click', applyConfiguration);
        els.recordButton.addEventListener('click', () => {
            if (state.recorder && state.recorder.mediaStream) {
                stopRecording(true);
            } else {
                startRecording();
            }
        });
        if (els.speechRateRange) {
            els.speechRateRange.addEventListener('input', (event) => {
                const value = parseFloat(event.target.value || '1.0');
                state.speechRate = value;
                updateSpeechRateDisplay(value);
            });
        }
        if (els.voiceSelect) {
            els.voiceSelect.addEventListener('change', () => {
                state.selectedVoice = els.voiceSelect.value;
                if (state.ws && state.ws.readyState === WebSocket.OPEN) {
                    applyConfiguration();
                }
            });
        }
        els.sendTextButton.addEventListener('click', sendTextMessage);
        els.textInput.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                sendTextMessage();
            }
        });
        window.addEventListener('beforeunload', () => {
            state.ws?.close();
        });

        loadVoices();
    }

    document.addEventListener('DOMContentLoaded', init);
})();
