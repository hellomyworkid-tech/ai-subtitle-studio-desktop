<p align="center">
  <img src="docs/icon.png" width="112" height="112" alt="AI 字幕工坊图标">
</p>

<h1 align="center">AI 字幕工坊</h1>

<p align="center">为 macOS 和 Windows 设计的桌面字幕制作工具</p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="#字幕工作流">字幕工作流</a> ·
  <a href="#识别模型怎么选">识别模型怎么选</a> ·
  <a href="#界面预览">界面预览</a> ·
  <a href="https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/issues/new/choose">功能建议</a> ·
  <a href="SECURITY.md">安全反馈</a>
</p>

**开发版 0.1.0**　[源码许可](LICENSE) · [构建说明](#构建桌面应用) · [数据与隐私](PRIVACY.md) · [第三方声明](NOTICE.md)

**[下载 Windows x64 安装包](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/releases/download/v0.1.0-beta.6/AI-Subtitle-Studio-0.1.0-Whisper-Quality-x64.exe)** · 0.1.0 Beta 6 · [更新说明与 SHA-256 校验文件](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/releases/tag/v0.1.0-beta.6)

Beta 6 改进了 Whisper XXL 的日语断句和说话人切换处的短对白处理，减少中文译文断词和相邻字幕重复。要在旧任务中使用新的断句方式，请先另存校对结果，再重新识别。仅需重译时，可勾选「忽略翻译记忆，重新翻译（仅本次）」。

安装包未签名。从 Beta 1 至 Beta 5 升级时，请先等正在安装的任务结束，退出程序（包括系统托盘），沿用原目录和安装范围[直接覆盖安装](#windows-覆盖升级)。**请勿先卸载旧版**。升级会保留模型、环境和设置。

## 字幕工作流

AI 字幕工坊把听写、校对、翻译和导出放在同一处。制作双语字幕时，你可以回听一句对白，修正原文，再检查译文和时间轴。

| 步骤 | 开发版功能 |
| --- | --- |
| 识别 | 导入本地视频，单个或批量生成带时间轴的字幕 |
| 校对 | 分句试听，调整原文、断句和时间，按需使用 AI 校正 |
| 翻译 | 选择本地模型或云端服务，对照原文编辑译文 |
| 导出 | 保存原文、译文或双语字幕，支持 SRT、ASS、VTT，也可将字幕压入视频 |

## 识别模型怎么选

在「设置」→「语音识别」中先选引擎，再选模型。三种引擎都在本机运行。

| 识别引擎 | 适合的素材 | 优势 | 局限 |
| --- | --- | --- | --- |
| [Whisper](https://github.com/openai/whisper) | 中英混说、语种不确定的视频 | 语言覆盖广，模型大小可选 | 小模型更容易听错，大模型耗时更长、内存占用更高 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 中、英、日、韩等语言的长访谈、课程 | 转写速度快，核显和纯 CPU 也有合适的型号 | 支持 14 种语言，Nano 版准确率略低 |
| [FunASR Paraformer-zh](https://huggingface.co/funasr/paraformer-zh) | 普通话讲座、播客 | 针对普通话优化，CPU 上也能较快识别 | 中英频繁切换时，英文词容易识别错 |

- **Paraformer** 可直接在识别设置中安装或更新至 FunASR 1.5.0。开启说话人分离后，按 350 毫秒的停顿检测短句，减少访谈中简短回答与前一句合并的情况。

- **Whisper** 可先试 `small`。快速预览选 `tiny` 或 `base`，更看重准确率可试 `medium`、`large-v2` 或 `large-v3`。
- 使用 **Cohere** 时，注重准确率可选 `Q5_K`，使用核显或显存有限可选 `Q4_K`，仅用 CPU 可选 `Nano Q8_0`。

在「设置」→「语音识别」选择 Cohere 后，「运行设备」会显示本机检测到的首选显卡。Windows 通过 Vulkan 加速。选「自动」会优先使用 GPU，失败时切换到 CPU。手动选「GPU」时，加速失败会停止并提示原因。Cohere 和 Whisper 分别保存设备选择。

### 说话人分离

在「设置」→「语音识别」里选择 CAM++ 或 pyannote，可分别点击「下载模型」和「安装环境」。两行都显示「已就绪」后即可使用。CAM++ 模型约 68 MB，免注册。pyannote 模型约 33 MB，首次下载需接受模型条款并填写 HF Token。

Windows x64 版会按设备显示 PyTorch 组件大小。模型和 PyTorch 大文件下载支持暂停、停止和断点续传。校验和安装期间请等待完成。

## 界面预览

**双语校对 · 暗房主题**

对照英文原文和中文译文，选中一行即可在右侧预览这句字幕。

![Windows 版双语校对界面，左侧按时间排列原文和译文，右侧显示选中句的预览和术语库](docs/screenshots/review.png)

**样式预览与压制导出 · 晨光主题**

分别调整两行字幕的字号和颜色，预览效果后再将字幕压入视频。

![Windows 版导出界面，预览区显示黄色中文译文和白色英文原文，下方可设置画质、字体和描边](docs/screenshots/export.png)

## 软件许可

AI 字幕工坊整体采用 [GNU 通用公共许可证第 3 版](LICENSE)（仅第 3 版，SPDX `GPL-3.0-only`）。你可以使用、研究、修改和分发本软件，也可以用于商业用途。对外分发时须遵守许可证，保留相关声明，按要求提供完整对应源码，并显著标明修改及日期。软件在法律允许的范围内不提供担保。

本项目选择的许可不改变第三方组件已有的授权。使用者自己的视频、音频和字幕不会仅因经过本软件处理就适用 GPL。模型、推理工具和云端服务的适用条款请单独核对。详情见 [NOTICE.md](NOTICE.md)。在应用内打开“设置 → 运行环境 → 软件许可与第三方声明”也可以离线查阅。

## 开发运行

需要 Node.js 22.12 或更高版本、npm 和 FFmpeg。开发语音识别功能时建议准备 Python 3.12 与 uv。首次下载 Electron、模型和识别依赖需要联网。仅校对已有字幕时可以直接打开 SRT、ASS 或 SSA 文件。

```sh
npm ci
npm run check
npm run electron
```

运行 `npm run dev` 可单独启动本地服务，默认监听 `127.0.0.1:5177`。不要转发包含访问令牌的页面地址。翻译设置和本地模型切换详见[模型配置](docs/model-config.md)。

### 回归测试

```sh
npm run test:unit
npm run test:smoke
node tools/audit-subtitle-quality.cjs
uv venv --python 3.12
uv pip install -r requirements-asr.lock.txt
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

上述命令适用于新检出的 macOS 工作区。已有虚拟环境可以沿用。Windows PowerShell 中将最后一行的解释器改为 `.venv\Scripts\python.exe`。少数测试依赖 Windows 或 Apple Silicon 的系统能力，复核结果时需记录跳过项。

## 构建桌面应用

请在对应的目标系统和架构上构建。各打包命令都会执行 `prepare:runtime`，校验 Electron 版本、生成第三方声明，并按 SHA-256 验证独立 Python 3.12.16 压缩包。构建不会从开发机现有 Python 目录复制解释器。离线复用压缩包时可用 `SUBTITLE_PYTHON_ARCHIVE` 指定与 [构建脚本](scripts/prepare-runtime.js) 对应的原始文件，仍会执行摘要检查。

| 目标 | 命令 | 产物 |
| --- | --- | --- |
| macOS Apple Silicon | `npm run dist:mac` | `release/` 中的 DMG |
| Windows x64 便携版 | `npm run dist:win` | `release/` 中的便携 EXE |
| Windows x64 安装版 | `npm run dist:win-installer` | `release/` 中的 NSIS 安装包 |
| Windows x64 精简安装版 | `npm run dist:win-installer-slim` | `release-slim/` 中的 NSIS 安装包 |
| Windows x64 本机调试 | `npm run dist:win-dir` | `release/win-unpacked/`，可能恢复已有用户数据 |

### Windows 安装版

在 Windows x64 上使用 PowerShell 运行下列命令。构建会生成可选择安装目录的 NSIS 安装包。当前测试版未配置 Windows 代码签名。

```powershell
npm ci
npm run check
npm run dist:win-installer
Get-FileHash .\release\*.exe -Algorithm SHA256
```

也可以手动运行 [Windows x64 installer](.github/workflows/windows.yml)。该流程会在干净的 Windows 环境中安装程序，比对许可文件，运行随包 Python，并检查应用本地服务能否启动。通过后仅保留 3 天测试产物，不自动创建 GitHub Release。

安装目录下的 `resources/app` 包含项目许可证、来源声明及 `licenses` 子目录。Electron、Chromium 及 npm 运行时声明位于 `resources/licenses`。Python 自带的声明位于 `resources/app/.uv-python/python/LICENSE.txt`。

### Windows 覆盖升级

先退出程序，包括系统托盘中的实例。直接运行新版安装包，沿用原安装目录和安装范围（当前用户或所有用户）。**请勿先卸载旧版**，单独卸载会删除安装目录下的 `data`。

从本分支构建的标准版和精简版安装包会在旧版卸载前把 `data` 临时移到同级目录，卸载结束后立即放回原位。模型、引擎、Python 环境、设置、历史任务和未完成的下载都会保留。用户配置目录以及安装目录外的 CUDA 缓存不参与移动。

如果升级中途断电，请在原目录重新运行新版安装包。安装器会检查同级的 `ai-subtitle-studio.upgrade-data-*` 目录。若原目录和临时目录各有一份数据，安装会停止并保留两份文件。请核对内容，勿直接删除其中一份。

在 Windows 上完成 `npm run prepare:runtime` 后，可用 `pwsh -File tests/windows-upgrade.ps1` 测试覆盖升级和失败恢复。测试使用独立的安装目录与注册表标识。

### macOS 构建

macOS 当前使用临时签名，未配置 Developer ID 签名和公证。构建 DMG 需要本机能够创建和挂载磁盘镜像。设置 `KEEP_MAC_UNPACKED=1` 可保留应用目录，供复查签名和实际文件使用。

```sh
KEEP_MAC_UNPACKED=1 npm run dist:mac
node tools/audit-bundle.cjs "release/mac-arm64/AI字幕工坊.app"
codesign --verify --deep --strict "release/mac-arm64/AI字幕工坊.app"
```

### 分发检查

打包程序在生成安装包前检查用户文件、构建路径、符号链接和随包声明。Windows 目录调试版会恢复本机数据，不能作为分发目录。如 Windows 原生依赖加载失败，请检查 [Microsoft Visual C++ v14 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。较大的识别引擎、模型和推理依赖在使用时按需获取。

本地打包命令不会自动上传安装包，应用也不会自动查询更新。交付前按[发布检查清单](docs/github-publish-checklist.md)核实源码、安装包和校验值。

## 数据目录

- macOS 打包版默认使用 `~/Library/Application Support/AI字幕工坊/`，任务和运行数据位于其中的 `data/`。
- Windows 打包版优先使用程序旁的 `data/`。目录不可写时使用 `%APPDATA%\AI字幕工坊\`，任务数据位于其 `data\` 子目录。
- 直接运行 Node 服务时默认使用项目里的 `data/`。Electron 开发模式的设置存放在当前用户的应用数据目录。开发环境可能与安装版共用设置，请在隔离账户中验证迁移。

[隐私说明](PRIVACY.md)列出各功能发送的数据、密钥保存方式和反馈前需要检查的内容。可能泄露隐私的问题请通过[私密渠道](SECURITY.md)报告。

## 安全机制

桌面版启动时后端会生成一次性访问令牌（`SUBTITLE_API_TOKEN`），窗口通过 `?token=` 注入，非豁免 API 请求需携带该令牌，防止本机其他进程或网页随意调用后端接口。

### 密钥与网络请求

- 新输入的云端 API Key 和 Hugging Face 令牌默认仅本次使用。桌面版点击“记住密钥”并确认后，密钥会在本机加密保存。重启后显示“已记住”，无需再次点击。普通 Node 服务不支持系统加密存储。
- 云端请求只使用与供应商和服务地址匹配的密钥。pyannote 只在需要下载模型时读取令牌。启动、自动保存和切换模型时均不会解密，已保存的密钥也不会回填到输入框。
- 旧版已加密的密钥可继续使用，旧版明文密钥可点击“迁移旧密钥”处理。取消迁移或拒绝授权会保留原凭据。换电脑或系统账户后可能需要重新填写。
- pyannote 首次下载需要先接受 [说话人分离](https://huggingface.co/pyannote/speaker-diarization-3.1) 和 [分割模型](https://huggingface.co/pyannote/segmentation-3.0) 的访问条款。只使用独立的只读令牌，令牌仅发往 Hugging Face 官方站点。模型就绪后推理使用离线缓存。
- 云端校正和翻译会将相关字幕文本发送给所选供应商。使用本地模型时，首次下载模型和安装依赖仍可能需要联网。
- 日志会过滤常见凭据及部分路径。分享问题前仍请检查截图与日志，勿转发使用过的数据目录、Cookies、完整日志或原始字幕。

## 环境变量

- `FFMPEG_DOWNLOAD_URL` 可指定 Windows FFmpeg 的 HTTPS 镜像。默认使用 GyanD 9.1 essentials。自选版本需同时配置从可信来源核实的 `FFMPEG_DOWNLOAD_SHA256`，镜像提供相同文件时可沿用默认摘要。
- `HF_ENDPOINT` 可指定公开模型的 HTTPS 下载端点。Whisper 默认先访问官方站点，无法连接时可匿名回退到镜像。pyannote 受限模型忽略这个选项。
- `PORT` 为本地服务端口，默认 5177。

## 隐私与仓库安全

请不要提交以下内容：

- `data/`：上传视频、提取音频、识别字幕、翻译结果、导出文件、任务记录。
- `release/`、`dist/`：打包产物和本地运行时。
- `.venv/`、`.uv-python/`、`.uv-cache/`、`node_modules/`、Electron/Node/Python 缓存。
- API Key、Cookies、`.env`、本地模型配置、运行日志。

发布前建议阅读：

- [GitHub 发布检查清单](docs/github-publish-checklist.md)

## 参与反馈

欢迎在 [Issues](https://github.com/hellomyworkid-tech/ai-subtitle-studio-desktop/issues) 描述使用场景和功能建议。请用虚构内容举例，避免上传原始视频、字幕、完整日志或含个人信息的截图。

涉及密钥、账户或数据安全的问题，请使用[私密报告渠道](SECURITY.md)。
