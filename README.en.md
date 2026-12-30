<p align="center">
  <img src="docs/icon.png" width="112" height="112" alt="AI Subtitle Studio icon">
</p>

<h1 align="center">AI Subtitle Studio</h1>

<p align="center">A desktop subtitle editor for macOS and Windows</p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="#choosing-a-speech-recognition-model">Speech recognition models</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/issues/new/choose">Feature requests</a> ·
  <a href="SECURITY.md">Security</a>
</p>

**Development version 0.1.0**　Source is available under [GPL-3.0-only](LICENSE). See the [third-party notices](NOTICE.md) and [privacy guide](PRIVACY.md).

**[Download the Windows x64 installer](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/releases/download/v0.1.0-beta.6/AI-Subtitle-Studio-0.1.0-Whisper-Quality-x64.exe)** · 0.1.0 Beta 6 · [Release notes and SHA-256 checksum](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/releases/tag/v0.1.0-beta.6)

Beta 6 improves Japanese segmentation in Whisper XXL and handles short replies at speaker changes more accurately. It also reduces split Chinese words and repeated translations across adjacent subtitles. To use the new timing on an existing project, save a copy of your edits and run recognition again. For translation alone, you can bypass translation memory for one run.

This installer is unsigned. Upgrading from Beta 1 through Beta 5 preserves models, runtimes and settings. The app automatically uses saved credentials on demand under the same Windows account.

Let any installation in progress finish, then quit the app, including the tray instance. Run the new installer with the same destination and user scope. **Do not uninstall the previous version first.** A standalone uninstall removes the installation folder, including `data`.

If power is lost during the upgrade, run the new installer again at the same location. The installer can restore the sibling `ai-subtitle-studio.upgrade-data-*` folder. If both folders exist, setup stops so you can check both copies.

## Workflow

The development build lets you replay a line of dialogue, correct the transcript, review the translation, and adjust timing in one place.

| Step | Features |
| --- | --- |
| Transcribe | Generate timed captions from one local video or a batch of files |
| Review | Replay individual cues, adjust text and timing, and optionally use AI proofreading |
| Translate | Choose a local model or cloud provider and edit translations alongside the original |
| Export | Save original, translated, or bilingual subtitles in SRT, ASS, or VTT format, or burn captions into video |

## Choosing a speech recognition model

In **Settings → Speech recognition**, select an engine, then a model. All three engines run locally.

| Engine | Best for | Strengths | Limitations |
| --- | --- | --- | --- |
| [Whisper](https://github.com/openai/whisper) | Mixed Mandarin and English, or an unknown language | Broad language coverage and a choice of model sizes | Smaller models make more mistakes. Larger ones take more time and memory. |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | Long interviews and lectures in languages such as Chinese, English, Japanese and Korean | Fast transcription, with options for integrated graphics and CPUs | Supports 14 languages. Nano sacrifices some accuracy. |
| [FunASR Paraformer-zh](https://huggingface.co/funasr/paraformer-zh) | Mandarin lectures and podcasts | Optimized for Mandarin and fast on a CPU | Can mishear English words when speakers switch languages frequently |

- Install or update **Paraformer** to FunASR 1.5.0 in the recognition settings. With speaker diarization enabled, a 350 ms pause can separate a short reply from the preceding sentence.

- **Whisper** — Start with `small`. Try `tiny` or `base` for a quick preview, or `medium`, `large-v2` or `large-v3` for higher accuracy.
- **Cohere** — Choose `Q5_K` for accuracy, `Q4_K` for integrated graphics or limited VRAM, or `Nano Q8_0` for CPU-only use.

Select Cohere under **Settings → Speech recognition** to see the preferred GPU detected on your computer. Windows uses Vulkan. **Auto** tries the GPU first and falls back to CPU on failure. **GPU** stops and reports an error if acceleration fails. The app saves separate device preferences for Cohere and Whisper.

### Speaker diarization

In **Settings → Speech recognition**, choose CAM++ or pyannote. Download the model and install the runtime separately. Both rows should show **Ready**. CAM++ needs about 68 MB of model files and no account. The pyannote models need about 33 MB. For the first download, accept the model terms and enter a Hugging Face token.

On Windows x64, the app shows the PyTorch download size for the selected device. You can pause, stop and resume model and PyTorch downloads. Wait for verification and installation to finish.

## Screenshots

**Bilingual review · Dark theme**

Compare the English dialogue with its Chinese translation. Select a line to preview both subtitles on the right.

![Windows editor with timed English and Chinese subtitles side by side, a preview of the selected line, and a glossary](docs/screenshots/review.png)

**Style preview and export · Light theme**

Set the size and color of each line separately, then preview the result before burning the subtitles into the video.

![Windows export view with yellow Chinese text above white English text and controls for video quality, font, and outline](docs/screenshots/export.png)

## Build from source

Use Node.js 22.12 or newer and npm. Run `npm ci`, `npm run check`, then `npm run electron`. Configure FFmpeg for media processing. Speech recognition engines and models may require additional downloads. Run `npm run test:unit` and `npm run test:smoke` to check the app.

On Windows x64, run `npm run dist:win-installer` to build the NSIS installer. On Apple silicon, run `npm run dist:mac` to build an ad hoc signed DMG. Build on the target system. Both commands verify the Python runtime, collect license notices and check the application for local data before packaging. See the [build guide](README.md#构建桌面应用).

The [manual Windows build](.github/workflows/windows.yml) installs the unsigned x64 test package on a clean runner, compares installed notices with their sources, starts the bundled Python interpreter and checks the app’s local service. Test artifacts expire after three days.

## Privacy and feedback

For sensitive recordings, use local transcription and translation and disable cloud proofreading. Initial setup may require network access to download models and dependencies. Cloud translation and proofreading send text to your chosen provider.

Share feature requests in [Issues](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/issues). Use fictional examples and omit recordings, private captions, full logs, and identifiable screenshots. [Report security concerns privately](SECURITY.md).
