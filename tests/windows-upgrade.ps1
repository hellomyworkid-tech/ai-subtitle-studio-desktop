# Windows PowerShell Core. Use a unique package, GUID, executable name and
# registry key so an existing user installation cannot be upgraded by this test.
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'Run this NSIS integration test on Windows.' }
$repo = Split-Path -Parent $PSScriptRoot
$builder = Join-Path $repo 'node_modules\.bin\electron-builder.cmd'
$guid = [Guid]::NewGuid().ToString()
$name = "studio-upgrade-probe-$guid"
$work = Join-Path $repo ".cache\$name"
$target = Join-Path $work '安装 测试\ai-subtitle-studio'
$data = Join-Path $target 'data'
$pending = "$target.upgrade-data-$guid"
$payload = Join-Path $work 'payload'
$registry = "HKCU:\Software\$guid"
$scriptPath = Join-Path $repo 'scripts\nsis-dir-append.nsh'
$python = Join-Path $repo 'dist\AI字幕工坊\.uv-python\python\python.exe'

function Build-TestPackage([string]$Version) {
  $settings = @{
    name = $name; version = '0.1.0'; description = 'NSIS test'; author = 'Test'
    build = @{
      electronVersion = (Get-Content -LiteralPath "$repo\package.json" -Raw | ConvertFrom-Json).devDependencies.electron
      appId = "org.example.$name"; productName = $name; publish = $null
      win = @{ target = @('nsis'); signAndEditExecutable = $false }
      nsis = @{
        guid = $guid; oneClick = $false; allowToChangeInstallationDirectory = $true
        createDesktopShortcut = $false; createStartMenuShortcut = $false
        runAfterFinish = $false; artifactName = "$Version.exe"
      }
    }
  }
  # Beta 1 used stock electron-builder removal. Its only customization was
  # on the interactive directory page, which /S skips.
  if ($Version -eq 'upgrade') { $settings.build.nsis.include = $scriptPath }
  $settings | ConvertTo-Json -Depth 9 | Set-Content -LiteralPath "$work\package.json" -Encoding utf8
  Set-Content -LiteralPath "$payload\version.txt" -Value $Version -Encoding ascii
  & $builder --projectDir $work --prepackaged $payload --win nsis --x64 --publish never
  if ($LASTEXITCODE) { throw "Build failed for $Version" }
}

function Invoke-TestSetup([string]$Version, [int]$Expected = 0, [string]$Destination = $target) {
  $exe = Join-Path $work "dist\$Version.exe"
  $proc = Start-Process -WindowStyle Hidden -FilePath $exe -ArgumentList "/S /currentuser /D=$Destination" -PassThru
  if (!$proc.WaitForExit(120000) -or $proc.ExitCode -ne $Expected) {
    throw "Installer $Version returned $($proc.ExitCode), expected $Expected"
  }
}

function Get-TestManifest {
  Get-ChildItem -LiteralPath $data -Recurse -Force -File | Get-FileHash -Algorithm SHA256 |
    ForEach-Object { "$($_.Hash) $($_.Path)" } | Sort-Object
}

function Confirm-Upgrade([string]$Expected) {
  if ((Get-ItemPropertyValue -LiteralPath $registry -Name InstallLocation) -ne $target) { throw 'Install location changed' }
  if ((Get-Content -LiteralPath "$target\version.txt" -Raw).Trim() -ne $Expected) { throw "Expected $Expected" }
  if (Compare-Object $manifest (Get-TestManifest)) { throw 'User files changed' }
  & "$data\.venv\Scripts\python.exe" -I -B -c 'import upgrade_probe; assert upgrade_probe.ok'
  if ($LASTEXITCODE) { throw 'Upgraded Python environment cannot load the original module' }
  Write-Output "Verified $Expected and $($manifest.Count) user files"
}

if ((Test-Path -LiteralPath $work) -or (Test-Path -LiteralPath $registry)) { throw 'Test ID collision' }
if (!(Test-Path -LiteralPath $python)) { throw 'Run npm run prepare:runtime first.' }
New-Item -ItemType Directory -Path "$payload\resources" | Out-Null
Set-Content -LiteralPath "$payload\$name.exe" -Value 'Not executable' -Encoding ascii
Build-TestPackage legacy
Build-TestPackage upgrade
Invoke-TestSetup legacy
& $python -I -B -m venv --without-pip "$data\.venv"
if ($LASTEXITCODE) { throw 'Could not create the test virtual environment' }
Set-Content -LiteralPath "$data\.venv\Lib\site-packages\upgrade_probe.py" -Value 'ok = True' -Encoding ascii
foreach ($relative in @(
  'models\cohere-asr\demo.gguf.part', 'models\whisper\model.bin', 'bin\crispasr\fixture.dll',
  '.venv-funasr\.deps-ok.json', '.venv-pyannote\.deps-ok.json', '.uv-cache\fixture',
  '.hf-cache\hub\fixture', 'model-settings.json', 'app-settings.json', 'window-state.json',
  'jobs.json', 'transcripts\历史 结果.srt'
)) {
  $file = Join-Path $data $relative
  New-Item -ItemType Directory -Path (Split-Path -Parent $file) -Force | Out-Null
  [IO.File]::WriteAllText($file, "$guid-$relative")
}
$manifest = @(Get-TestManifest)
Confirm-Upgrade legacy
Invoke-TestSetup upgrade
Confirm-Upgrade upgrade

# Don't touch a different target or displace either side of a collision.
Invoke-TestSetup upgrade 2 "$work\another\ai-subtitle-studio"
Confirm-Upgrade upgrade
New-Item -ItemType Directory -Path $pending | Out-Null
[IO.File]::WriteAllText("$pending\conflict", 'independent')
Invoke-TestSetup upgrade 2
Confirm-Upgrade upgrade
if ([IO.File]::ReadAllText("$pending\conflict") -ne 'independent') { throw 'Lost another copy' }
[IO.File]::Delete("$pending\conflict")
[IO.Directory]::Delete($pending, $false)

# Simulate interruption after the directory move, then exercise a real
# uninstall failure. A locked application file forces NSIS to roll back.
[IO.Directory]::Move($data, $pending)
Invoke-TestSetup upgrade
Confirm-Upgrade upgrade
$lock = [IO.File]::Open("$target\version.txt", 'Open', 'Read', 'Read')
try { Invoke-TestSetup upgrade 2 } finally { $lock.Dispose() }
Confirm-Upgrade upgrade
Invoke-TestSetup upgrade
Confirm-Upgrade upgrade
if (Test-Path -LiteralPath $pending) { throw 'Recovery folder left behind' }

# Remove only the disposable installation. Keep the two fixtures for inspection.
$uninstall = Join-Path $target "Uninstall $name.exe"
$proc = Start-Process -WindowStyle Hidden -FilePath $uninstall -ArgumentList "/S /currentuser _?=$target" -PassThru
if (!$proc.WaitForExit(60000) -or $proc.ExitCode -ne 0 -or (Test-Path -LiteralPath $registry)) {
  throw 'Test uninstall failed'
}
Write-Output 'Windows in-place upgrade checks passed.'
