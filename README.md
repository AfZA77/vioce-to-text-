# Offline Audio-to-Text Transcription System

This project is being built phase by phase as a fully local meeting transcription system for Urdu, English, and Urdu-English mixed speech.

## Phase 1 Status

Completed in this folder:

```powershell
D:\Progarmming\voice to text
```

Local virtual environment:

```powershell
.\venv
```

Verified imports:

```powershell
.\venv\Scripts\python.exe -c "import faster_whisper, sherpa_onnx, soundfile, librosa, numpy, flask; print('OK')"
```

Expected output:

```text
OK
```

## Phase 2 Status

Phase 2 verifies audio loading and preprocessing only.

Implemented:

- audio file validation
- audio decoding through `soundfile`, with `librosa` fallback
- stereo-to-mono conversion using channel averaging
- 16 kHz resampling
- float32 in-memory audio
- PCM WAV preprocessing output
- duration and channel reporting

Run the self-test:

```powershell
.\venv\Scripts\python.exe app.py --self-test
```

Expected output includes:

```text
Loading audio...
Preprocessing completed.
Processed sample rate: 16000 Hz
Processed channels: 1
Processed dtype: float32
Status: OK
```

Run against your own audio:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav"
```

MP3 and M4A support depends on the local decoder stack. If decoding fails, install FFmpeg and add it to `PATH`.

## Phase 3 Status

Phase 3 adds local CPU transcription with `faster-whisper`.

Implemented:

- `faster-whisper` service in `services/transcription_service.py`
- CPU INT8 model loading
- selectable model: `small` or `medium`
- selectable language mode: `auto`, `ur`, or `en`
- VAD enabled
- anti-repetition settings enabled
- no translation; `task="transcribe"`
- UTF-8 clean TXT export
- UTF-8 timestamp TXT export

Run transcription:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --transcribe --model small --language ur
```

Use `--language auto` for mixed-language auto detection:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --transcribe --model small --language auto
```

Use `--language en` for English-dominant audio:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --transcribe --model small --language en
```

The first model run may download model files into:

```powershell
.\models\whisper
```

After the model is downloaded, test offline loading:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --transcribe --model small --language ur --offline
```

Generated files:

```text
outputs/
  clean_transcription.txt
  timestamp_transcription.txt
```

## Phase 4 Status

Phase 4 adds local speaker diarization with `sherpa-onnx`.

Implemented:

- separate `services/diarization_service.py`
- local `sherpa-onnx` speaker diarization
- pyannote segmentation ONNX model path
- WeSpeaker VoxCeleb embedding model path
- auto speaker count with configurable threshold
- manual known speaker count
- stable `Person 1`, `Person 2`, `Person 3` labels
- UTF-8 `outputs/speaker_timeline.txt`

Download Phase 4 models once:

```powershell
Invoke-WebRequest -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" -OutFile ".\models\sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
tar -xjf ".\models\sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" -C ".\models"
Remove-Item ".\models\sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
Invoke-WebRequest -Uri "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx" -OutFile ".\models\wespeaker_en_voxceleb_resnet34.onnx"
```

Run auto speaker detection:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --diarize --speakers auto --speaker-threshold 0.80
```

Run known speaker count:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --diarize --speakers 4
```

Generated file:

```text
outputs/
  speaker_timeline.txt
```

Automatic speaker count is only a starting point. If it over-detects speakers, rerun with a known speaker count such as `--speakers 3` or tune `--speaker-threshold`.

## Phase 5 Status

Phase 5 adds timestamp-based transcript/speaker merging.

Implemented:

- separate `services/transcript_merge_service.py`
- maximum temporal overlap speaker assignment
- midpoint/nearest-speaker fallback when no overlap is found
- stable `Person 1`, `Person 2`, `Person 3` labels from diarization
- optional uncertain overlap marker
- consecutive same-speaker merge
- UTF-8 `outputs/speaker_transcription.txt`

Run the full pipeline:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --full --model small --language ur --speakers 4 --offline
```

Equivalent:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --transcribe --diarize --model small --language ur --speakers 4 --offline
```

Generated files:

```text
outputs/
  clean_transcription.txt
  timestamp_transcription.txt
  speaker_timeline.txt
  speaker_transcription.txt
```

## Phase 6 Status

Phase 6 hardens the backend pipeline for longer recordings.

Implemented:

- one preprocessing pass for the full pipeline
- reused mono 16 kHz audio for both Whisper and sherpa-onnx
- sequential processing: transcription first, diarization second, merge last
- controlled temporary converted-audio cleanup through `DELETE_TEMP_FILES`
- elapsed-time reporting for the full pipeline
- reusable `services/pipeline_service.py`

Recommended full run:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --full --model small --language ur --speakers 4 --offline
```

For low-resource machines, start with `--model small`. Test `--model medium` only after `small` is stable on the same hardware.

## Hardware Profile

Current default configuration is tuned for:

```text
CPU: 4 logical processors
RAM: 16 GB
GPU: NVIDIA GTX 1660 SUPER 6 GB
Target utilization: about 50%
```

Configuration applied:

```python
RESOURCE_PROFILE = "balanced_50_percent"
RESOURCE_CPU_THREADS = 2
MAX_CONCURRENT_JOBS = 1
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_CPU_THREADS = 2
WHISPER_NUM_WORKERS = 1
WHISPER_BEAM_SIZE = 2
SPEAKER_NUM_THREADS = 2
```

This keeps processing sequential and CPU-limited. The GTX 1660 SUPER is not enabled by default because the verified installation is CPU/offline and GPU mode requires a matching CUDA/cuDNN setup. Use `medium` only when the machine is idle and you can tolerate higher RAM/CPU use.

Medium model usage with the same 50% CPU cap:

```powershell
.\venv\Scripts\python.exe app.py --audio "C:\path\to\meeting.wav" --full --model medium --language ur --speakers 4 --offline
```

The UI `Medium` option uses the same resource caps:

```python
WHISPER_CPU_THREADS = 2
WHISPER_NUM_WORKERS = 1
WHISPER_BEAM_SIZE = 2
```

## Final Phase Status

The final phase adds a lightweight Flask interface.

Implemented:

- upload form for audio files
- language selector
- speaker-count selector with custom option
- Whisper model selector
- progress polling
- transcript preview
- copy transcript button
- download buttons for clean, timestamped, and speaker-labelled TXT
- optional local Urdu-to-English translation button
- automatic short and detailed English summaries after translation
- persistent previous-job history
- one active processing job at a time
- uploaded audio cleanup after successful processing

Run the web interface:

```powershell
.\venv\Scripts\python.exe web_app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Local English Translation

The web UI includes a `Translate English` button. It translates the speaker-labelled transcript into English as a separate output and does not replace the original Urdu/English transcript.

Translation runs locally. The rough translation is produced by the local speech/translation pipeline, then a local Ollama LLM refines the English translation and creates topic-aware summaries. No cloud translation API is used.

Recommended local LLM:

```powershell
ollama pull qwen3:14b
```

Start Ollama before pressing `Translate English`:

```powershell
ollama serve
```

The default local LLM settings are in `config.py`:

```python
LOCAL_LLM_ENABLED = True
LOCAL_LLM_PROVIDER = "ollama"
LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434"
LOCAL_LLM_MODEL = "qwen3:14b"
```

For lower-memory machines, use Qwen3 8B:

```powershell
ollama pull qwen3:8b
$env:LOCAL_LLM_MODEL="qwen3:8b"
.\venv\Scripts\python.exe web_app.py
```

To disable the LLM refinement and use the older local extractive summary:

```powershell
$env:LOCAL_LLM_ENABLED="0"
.\venv\Scripts\python.exe web_app.py
```

Model file:

```text
models/translation/translate-ur_en-1_9.argosmodel
```

Installed local package directory:

```text
models/translation/packages
```

Local Argos/MiniSBD data directory:

```text
models/translation/data
```

Generated file:

```text
outputs/english_translation.txt
outputs/summary.txt
outputs/detailed_summary.txt
```

### Local LLM Hardware Requirements

Recommended for this project:

```text
Qwen3 14B, 4-bit through Ollama
RAM: 16 GB minimum, 24 GB+ preferred
GPU: optional; 8 GB+ VRAM preferred for useful acceleration
Disk: about 10 GB free for the model
```

On the current 16 GB RAM and GTX 1660 SUPER 6 GB profile, `qwen3:14b` should be treated as the quality option and may be slow. If Windows starts swapping memory or translation takes too long, use `qwen3:8b`.

Approximate choices:

```text
qwen3:8b   - lower RAM, faster, lower quality
qwen3:14b  - best balance for this app
qwen3:32b  - better quality, needs roughly 32 GB+ RAM
```

## History

Completed web jobs are copied into:

```text
history/<job_id>/
```

Each saved job keeps its own copies of:

```text
clean_transcription.txt
timestamp_transcription.txt
speaker_timeline.txt
speaker_transcription.txt
english_translation.txt
summary.txt
detailed_summary.txt
```

The web UI `History` panel can load previous jobs and download their saved files.

## Privacy

The application is designed for local processing. No OpenAI API, Google Speech API, Azure Speech, AWS Transcribe, cloud upload, API key, or Hugging Face token is used by the Phase 2 code.

## Windows Requirement

For later `faster-whisper` use on Windows, install Microsoft Visual C++ Redistributable:

```powershell
winget install --id Microsoft.VCRedist.2015+.x64 -e
```
