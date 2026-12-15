# AI 字幕工坊的第三方组件与来源

Copyright (C) 2026 AI Subtitle Studio contributors

AI 字幕工坊的整体软件及本项目自行创作的代码按 [GNU 通用公共许可证第 3 版](LICENSE)（仅第 3 版）发布。允许在该许可条件下修改及再分发，在法律允许的范围内不提供担保。第三方内容保留各自的版权和授权条款。本文记录来源及修改，不改变上游授权范围。

SPDX-License-Identifier: GPL-3.0-only

## 字幕处理的来源

本项目开发期间使用过 [VideoCaptioner](https://github.com/WEIFENG2333/VideoCaptioner) 的参考文件。上游作者为 WEIFENG2333 与该项目贡献者。核对版本为 [95842ec](https://github.com/WEIFENG2333/VideoCaptioner/tree/95842ecb5618c0b6a548a336bdfb0eb859bdb501)，上游项目元数据标注 GPL-3.0。其[原许可证文本](licenses/VideoCaptioner-GPL-3.0.txt)附录写有项目名称、Copyright (C) 2025 Weifeng 及第 3 版或以后版本的许可措辞。本项目对整体软件选用第 3 版，保留原始声明。

- 早期版本从上游 split/split.py 移植过短字幕合并规则，校正提示词曾使用 prompts/optimize/subtitle.md 中的文字。开发时也参考过 split/alignment.py、optimize/optimize.py、translate/llm_translator.py 和 prompts/translate/standard.md。以上位置均相对于上游的 videocaptioner/core 目录。
- 2026 年 12 月 15 日移除了六份参考副本。server.js 中的短句合并改为按顺序构造输出列表并保留组内说话人约束，兼容既有字幕的长度和停顿阈值。校正系统提示词重新编写，保留按字幕编号核对、术语参考和反馈重试流程。

## 界面图标

`index.html` 和 `app.js` 中部分内联 SVG 使用或改编自 [Feather v4.29.2](https://github.com/feathericons/feather/tree/1b002399e8758fb2bccea4d07312dc9e0f43dcb8)。包括上传、播放、暂停、终端、搜索、链接等图形。应用调整了尺寸、线宽及部分形状。Copyright (c) 2013-2023 Cole Bemis。随附 [MIT 许可全文](licenses/Feather-MIT.txt)。

## 桌面应用

- [Electron](https://github.com/electron/electron) 及 Chromium 的声明取自构建时使用的发行包，置于应用资源的 licenses 目录。
- 运行时 npm 依赖清单由锁文件和安装目录生成。当前版本已移除自动更新模块。
- [CPython](https://www.python.org/) 运行时来自 [Python Build Standalone](https://github.com/astral-sh/python-build-standalone)。保留运行时已有声明，另附 [Python 原生依赖许可汇编](licenses/Python-runtime.txt)。汇编按三个目标平台同版本完整构建中 PYTHON.json 引用的许可文件去重，列出来源、版本和 SHA-256。各平台的实际组件有所不同。

## 按需获取的工具和模型

| 功能 | 主要来源 |
| --- | --- |
| 视频导入与字幕压制 | [yt-dlp](https://github.com/yt-dlp/yt-dlp)、[FFmpeg](https://ffmpeg.org/legal.html)、[Windows essentials 构建](https://github.com/GyanD/codexffmpeg) |
| 语音识别 | [faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[Faster-Whisper-XXL](https://github.com/Purfview/whisper-standalone-win)、[MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)、[FunASR](https://github.com/modelscope/FunASR) |
| 说话人分离 | [pyannote.audio](https://github.com/pyannote/pyannote-audio)、[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)、[segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) |
| Cohere 语音识别 | [CrispASR](https://github.com/CrispStrobe/CrispASR)、[Transcribe 2.0 GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)、[Nano GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) |
| 本地翻译 | [llama.cpp](https://github.com/ggml-org/llama.cpp)、腾讯 Hy-MT2 GGUF 的 [1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF)、[7B](https://huggingface.co/tencent/Hy-MT2-7B-GGUF)、[30B-A3B](https://huggingface.co/tencent/Hy-MT2-30B-A3B-GGUF) |
| Windows 辅助工具 | [7-Zip](https://www.7-zip.org/license.txt)、[Microsoft Visual C++ 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) |

模型权重、推理引擎和云端服务分别受其提供方条款约束。发布构建不预置用户模型、令牌或从开发机系统目录提取的微软 DLL。使用受限模型时请在自己的账户下接受对应条款。
