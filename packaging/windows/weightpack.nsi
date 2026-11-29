; Weightpack installer for Windows: wpk and wpkd, the Python build worker and
; reference engine (with uv), and wpkd as a logon task. It installs for the
; current user and needs no administrator rights.
;
;   makensis -DVERSION=0.1.0 -DBINDIR=dist/windows -DWHEEL=path/to/weightpack_worker-0.1.0-py3-none-any.whl \
;            -DWHEELNAME=weightpack_worker-0.1.0-py3-none-any.whl -DOUTFILE=weightpack_0.1.0_windows_amd64_setup.exe \
;            packaging/windows/weightpack.nsi
;
; BINDIR holds wpk.exe and wpkd.exe. Silent install: setup.exe /S.

Unicode true
SetCompressor /SOLID lzma

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "WordFunc.nsh"

!ifndef VERSION
  !error "pass -DVERSION=x.y.z"
!endif

Name "Weightpack ${VERSION}"
OutFile "${OUTFILE}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\Weightpack"
InstallDirRegKey HKCU "Software\Weightpack" "InstallDir"
BrandingText "Weightpack ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "Weightpack"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "Weightpack installer"
VIAddVersionKey "LegalCopyright" "Weightpack contributors, Apache-2.0"

!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Weightpack"

!define MUI_ICON "weightpack.ico"
!define MUI_UNICON "weightpack.ico"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_SMALLDESC
!define MUI_FINISHPAGE_TEXT "Weightpack is installed. Open a new terminal and run:$\r$\n$\r$\n    wpk doctor$\r$\n$\r$\nto check the daemon, the worker and your device."
!define MUI_FINISHPAGE_LINK "Quickstart"
!define MUI_FINISHPAGE_LINK_LOCATION "https://github.com/rizkaitbrik/weightpack/blob/main/docs/quickstart.md"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\..\LICENSE"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

; PowerShell edits the user's PATH: SetEnvironmentVariable also tells open
; programs that it changed.
!macro UserPath Op
  nsExec::ExecToLog `powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$$d = '$INSTDIR\bin'; $$p = [Environment]::GetEnvironmentVariable('Path', 'User'); $$parts = @(($$p -split ';') | Where-Object { $$_ -and $$_ -ne $$d }); if ('${Op}' -eq 'add') { $$parts += $$d }; [Environment]::SetEnvironmentVariable('Path', ($$parts -join ';'), 'User')"`
  Pop $0
!macroend

Section "Weightpack (wpk and wpkd)" SecCore
  SectionIn RO
  SetOutPath "$INSTDIR\bin"
  File "${BINDIR}\wpk.exe"
  File "${BINDIR}\wpkd.exe"
  SetOutPath "$INSTDIR"
  File "weightpack.ico"
  File "..\..\LICENSE"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  WriteRegStr HKCU "Software\Weightpack" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "Weightpack"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "Weightpack contributors"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\weightpack.ico"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "https://github.com/rizkaitbrik/weightpack"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1

  DetailPrint "Adding $INSTDIR\bin to your PATH"
  !insertmacro UserPath add
SectionEnd

Section "Build worker and engine (uv)" SecWorker
  nsExec::ExecToStack 'uv --version'
  Pop $0
  Pop $1
  ${If} $0 != 0
    DetailPrint "uv is not installed, so the build worker and engine were skipped."
    DetailPrint "Install uv (https://docs.astral.sh/uv/), then run this installer again."
    MessageBox MB_ICONINFORMATION|MB_OK "uv is not installed, so the build worker and engine were skipped.$\r$\n$\r$\nInstall uv from https://docs.astral.sh/uv/ and run this installer again." /SD IDOK
    Goto done
  ${EndIf}

  InitPluginsDir
  File "/oname=$PLUGINSDIR\${WHEELNAME}" "${WHEEL}"
  ${WordReplace} "$PLUGINSDIR\${WHEELNAME}" "\" "/" "+" $R0

  ; NVIDIA GPUs need torch's CUDA build; PyPI's Windows torch is CPU-only.
  StrCpy $R1 ""
  nsExec::ExecToStack 'nvidia-smi -L'
  Pop $0
  Pop $1
  ${If} $0 == 0
    DetailPrint "NVIDIA GPU found: installing torch with CUDA"
    StrCpy $R1 " --index https://download.pytorch.org/whl/cu128"
  ${EndIf}

  DetailPrint "Installing weightpack-worker[serve] with uv (downloads torch; this takes a few minutes)"
  nsExec::ExecToLog 'uv tool install --force$R1 "weightpack-worker[serve] @ file:///$R0"'
  Pop $0
  ${If} $0 != 0
    DetailPrint "uv tool install failed ($0)"
    MessageBox MB_ICONEXCLAMATION|MB_OK "Installing the build worker with uv failed. See the details, then run:$\r$\n$\r$\n  uv tool install $\"weightpack-worker[serve] @ https://github.com/rizkaitbrik/weightpack/releases/download/v${VERSION}/${WHEELNAME}$\"" /SD IDOK
    Goto done
  ${EndIf}
  ; Put uv's tool directory on PATH, so wpkd finds the worker at logon.
  nsExec::ExecToLog 'uv tool update-shell'
  Pop $0
done:
SectionEnd

Section "Start wpkd at logon" SecService
  ; This process's PATH predates the worker install, so put uv's tool
  ; directory first. cmd extends PATH itself: NSIS strings stop at 1024
  ; characters, which would cut a long PATH short.
  StrCpy $1 ""
  nsExec::ExecToStack 'uv tool dir --bin'
  Pop $0
  Pop $1
  ${If} $0 == 0
    ${WordReplace} "$1" "$\r" "" "+" $1
    ${WordReplace} "$1" "$\n" "" "+" $1
  ${Else}
    StrCpy $1 ""
  ${EndIf}
  DetailPrint "Installing the wpkd logon task"
  nsExec::ExecToLog '"$SYSDIR\cmd.exe" /d /c "set "PATH=$1;%PATH%" && "$INSTDIR\bin\wpk.exe" service install --wpkd "$INSTDIR\bin\wpkd.exe""'
  Pop $0
  ${If} $0 != 0
    DetailPrint "wpk service install failed ($0); start wpkd later with: wpk service install"
  ${EndIf}
SectionEnd

LangString DESC_Core ${LANG_ENGLISH} "The wpk command and the wpkd daemon, added to your PATH."
LangString DESC_Worker ${LANG_ENGLISH} "The Python build worker and reference serving engine (torch, transformers, PEFT), installed with uv."
LangString DESC_Service ${LANG_ENGLISH} "Run wpkd at logon as a scheduled task, without a window. Its log is %USERPROFILE%\.weightpack\wpkd.log."
!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} $(DESC_Core)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecWorker} $(DESC_Worker)
  !insertmacro MUI_DESCRIPTION_TEXT ${SecService} $(DESC_Service)
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  nsExec::ExecToLog '"$INSTDIR\bin\wpk.exe" service uninstall'
  Pop $0
  nsExec::ExecToLog 'uv tool uninstall weightpack-worker'
  Pop $0
  !insertmacro UserPath remove
  Delete "$INSTDIR\bin\wpk.exe"
  Delete "$INSTDIR\bin\wpkd.exe"
  RMDir "$INSTDIR\bin"
  Delete "$INSTDIR\weightpack.ico"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
  DeleteRegKey HKCU "Software\Weightpack"
  DetailPrint "Your images in %USERPROFILE%\.weightpack were kept."
SectionEnd
