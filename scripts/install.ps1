# Installs Weightpack on Windows: wpk and wpkd, then the Python build worker
# and the reference serving engine (weightpack-worker[serve]) with uv.
#
#   irm https://raw.githubusercontent.com/rizkaitbrik/weightpack/main/scripts/install.ps1 | iex
#
# The setup .exe on the releases page does the same with a wizard.
#
# Environment:
#   WPK_VERSION      release to install, such as 0.2.0 (default: the latest)
#   WPK_INSTALL_DIR  where wpk.exe and wpkd.exe go (default: %LOCALAPPDATA%\Programs\Weightpack\bin)
#   WPK_NO_WORKER=1  skip the Python worker and engine
#   WPK_SERVICE=1    then run `wpk service install`, so wpkd starts at logon
#   WPK_RELEASES     releases URL (default: https://github.com/rizkaitbrik/weightpack/releases)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Fail throws rather than exits, so `irm | iex` keeps the terminal open.
function Fail($msg) { throw "install: $msg" }

$releases = if ($env:WPK_RELEASES) { $env:WPK_RELEASES } else { 'https://github.com/rizkaitbrik/weightpack/releases' }
$dir = if ($env:WPK_INSTALL_DIR) { $env:WPK_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\Weightpack\bin' }

$arch = $env:PROCESSOR_ARCHITECTURE
if ($arch -ne 'AMD64') { Fail "unsupported CPU architecture $arch; Weightpack for Windows runs on x64" }

if ($env:WPK_VERSION) {
  $version = $env:WPK_VERSION.TrimStart('v')
} else {
  # The latest release redirects to its tag page; no API token needed.
  try {
    $r = Invoke-WebRequest -UseBasicParsing -Method Head "$releases/latest"
    $version = ($r.BaseResponse.ResponseUri, $r.BaseResponse.RequestMessage.RequestUri | Where-Object { $_ })[0].Segments[-1].TrimStart('v')
  } catch { Fail "cannot reach $releases" }
  if (-not $version -or $version -eq 'latest') { Fail "no release found at $releases" }
}

$archive = "weightpack_${version}_windows_amd64.zip"
$base = "$releases/download/v$version"
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("wpk-" + [Guid]::NewGuid())
New-Item -ItemType Directory $tmp | Out-Null
try {
  Write-Host "Downloading Weightpack $version for windows/amd64"
  try {
    Invoke-WebRequest -UseBasicParsing "$base/$archive" -OutFile "$tmp\$archive"
    Invoke-WebRequest -UseBasicParsing "$base/checksums.txt" -OutFile "$tmp\checksums.txt"
  } catch { Fail "cannot download from $base" }

  # Verify checks a download against checksums.txt.
  function Verify($file) {
    $line = Get-Content "$tmp\checksums.txt" | Where-Object { ($_ -split '\s+')[1] -eq $file }
    if (-not $line) { Fail "checksums.txt does not list $file" }
    $want = ($line -split '\s+')[0]
    $got = (Get-FileHash -Algorithm SHA256 "$tmp\$file").Hash.ToLower()
    if ($got -ne $want) { Fail "checksum mismatch for ${file}: got $got, want $want" }
  }
  Verify $archive

  Expand-Archive "$tmp\$archive" -DestinationPath "$tmp\x"
  New-Item -ItemType Directory -Force $dir | Out-Null
  foreach ($bin in 'wpk.exe', 'wpkd.exe') {
    if (-not (Test-Path "$tmp\x\$bin")) { Fail "$archive has no $bin" }
    Copy-Item -Force "$tmp\x\$bin" (Join-Path $dir $bin)
  }
  Write-Host "Installed wpk and wpkd in $dir"

  if ($env:WPK_NO_WORKER -ne '1') {
    $wheel = "weightpack_worker-$version-py3-none-any.whl"
    if (Get-Command uv -ErrorAction SilentlyContinue) {
      Write-Host "Installing the build worker and serving engine (weightpack-worker[serve]) with uv"
      Invoke-WebRequest -UseBasicParsing "$base/$wheel" -OutFile "$tmp\$wheel"
      Verify $wheel
      $index = @()
      if ((Get-Command nvidia-smi -ErrorAction SilentlyContinue) -and (& nvidia-smi -L 2>$null)) {
        # PyPI's Windows torch is CPU-only.
        Write-Host "NVIDIA GPU found: installing torch with CUDA"
        $index = @('--index', 'https://download.pytorch.org/whl/cu128')
      }
      $url = 'file:///' + ("$tmp\$wheel" -replace '\\', '/')
      & uv tool install --force @index "weightpack-worker[serve] @ $url"
      if ($LASTEXITCODE -ne 0) { Fail "uv tool install failed" }
      & uv tool update-shell | Out-Null
      $env:Path = "$(& uv tool dir --bin);$env:Path"
    } else {
      Write-Host ""
      Write-Host "uv is not installed, so the build worker and engine were skipped."
      Write-Host "Install uv (https://docs.astral.sh/uv/), then run:"
      Write-Host "  uv tool install `"weightpack-worker[serve] @ $base/$wheel`""
    }
  }
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($userPath -split ';') -notcontains $dir) {
  [Environment]::SetEnvironmentVariable('Path', (@(($userPath -split ';') | Where-Object { $_ }) + $dir) -join ';', 'User')
  Write-Host "Added $dir to your PATH; open a new terminal to use wpk."
}
$env:Path = "$dir;$env:Path"

if ($env:WPK_SERVICE -eq '1') {
  & (Join-Path $dir 'wpk.exe') service install --wpkd (Join-Path $dir 'wpkd.exe')
} else {
  Write-Host ""
  Write-Host "Start the daemon at logon with: wpk service install"
}
Write-Host "Then check the machine with: wpk doctor"
