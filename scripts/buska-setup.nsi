; BUSKA per-user Windows installer (NSIS 3.x / MUI2)
; Built manually with:
;   /DVERSION=x.y.z /DPAYLOAD=<staged-vodka-win64-dir> /DICON=<icon.ico> /DOUTFILE=<BUSKA-Setup.exe>
;
; Installs into %LOCALAPPDATA%\BUSKA (never the Desktop; only a shortcut
; lands there). The launcher and runtime binaries keep their vodka*.exe
; names and share the VODKA profile folder (%APPDATA%\app.skuza.vodka),
; so saves from an existing VODKA install are already visible; the
; carry-over step below additionally copies saves/settings from the
; legacy %LOCALAPPDATA%\larp\data root when present.

Unicode True

!include "MUI2.nsh"

!ifndef VERSION
  !error "VERSION must be defined (/DVERSION=x.y.z)"
!endif
!ifndef PAYLOAD
  !error "PAYLOAD must be defined (/DPAYLOAD=path)"
!endif
!ifndef ICON
  !error "ICON must be defined (/DICON=path)"
!endif
!ifndef OUTFILE
  !error "OUTFILE must be defined (/DOUTFILE=path)"
!endif

!define APP_NAME "BUSKA"
!define PUBLISHER "skuza-oss"
!define WEBSITE "https://vodka.build/"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}"
!define APP_KEY "Software\${APP_NAME}"

Name "${APP_NAME} ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\${APP_NAME}"
InstallDirRegKey HKCU "${APP_KEY}" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
ShowInstDetails show
ShowUnInstDetails show

; Modern UI configuration
!define MUI_ABORTWARNING
!define MUI_ICON "${ICON}"
!define MUI_UNICON "${ICON}"
!define MUI_WELCOMEPAGE_TITLE "Install ${APP_NAME} ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "This wizard installs ${APP_NAME} and its launcher into your user folder (no administrator rights needed).$\r$\n$\r$\nAfter installation, launch ${APP_NAME} from your Desktop or Start Menu shortcut to set up your files and start playing."
!define MUI_FINISHPAGE_RUN "$INSTDIR\vodka-launcher.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${APP_NAME}"
!define MUI_FINISHPAGE_NOAUTOCLOSE

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "English"

Section "Install" SecInstall
  SetOutPath "$INSTDIR"

  ; Copy only the release payload; never delete user-downloaded runtimes
  ; (dlss, fsr, streamline, D3D12, xess, mfg, mods, bindings.ini) on upgrade.
  File /r "${PAYLOAD}\*.*"

  ; Save install dir for future upgrades
  WriteRegStr HKCU "${APP_KEY}" "InstallDir" "$INSTDIR"

  ; Write uninstaller and HKCU Add/Remove Programs metadata
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Carry over saves/settings from an existing VODKA install's legacy
  ; data root (%LOCALAPPDATA%\larp\data\<titleId>) into the shared
  ; profile folder the launcher reads (%APPDATA%\app.skuza.vodka\data).
  ; Only destinations that do not exist yet are filled; current saves
  ; always win. The current-layout profile needs no copy (same folder).
  DetailPrint "Carrying over existing VODKA saves..."
  FileOpen $0 "$TEMP\buska-carry-saves.ps1" w
  FileWrite $0 "$$destRoot = Join-Path $$env:APPDATA 'app.skuza.vodka\data'$\r$\n"
  FileWrite $0 "$$srcRoot = Join-Path $$env:LOCALAPPDATA 'larp\data'$\r$\n"
  FileWrite $0 "if (Test-Path $$srcRoot) {$\r$\n"
  FileWrite $0 "  Get-ChildItem $$srcRoot -Directory | ForEach-Object {$\r$\n"
  FileWrite $0 "    $$srcSaves = Join-Path $$_.FullName 'saves'$\r$\n"
  FileWrite $0 "    $$dstDir = Join-Path $$destRoot $$_.Name$\r$\n"
  FileWrite $0 "    $$dstSaves = Join-Path $$dstDir 'saves'$\r$\n"
  FileWrite $0 "    if ((Test-Path $$srcSaves) -and !(Test-Path $$dstSaves)) {$\r$\n"
  FileWrite $0 "      New-Item -ItemType Directory -Force $$dstDir | Out-Null$\r$\n"
  FileWrite $0 "      Copy-Item -Recurse -Force $$srcSaves $$dstSaves$\r$\n"
  FileWrite $0 "    }$\r$\n"
  FileWrite $0 "    $$srcIni = Join-Path $$_.FullName 'settings.ini'$\r$\n"
  FileWrite $0 "    $$dstIni = Join-Path $$dstDir 'settings.ini'$\r$\n"
  FileWrite $0 "    if ((Test-Path $$srcIni) -and !(Test-Path $$dstIni)) {$\r$\n"
  FileWrite $0 "      New-Item -ItemType Directory -Force $$dstDir | Out-Null$\r$\n"
  FileWrite $0 "      Copy-Item -Force $$srcIni $$dstIni$\r$\n"
  FileWrite $0 "    }$\r$\n"
  FileWrite $0 "  }$\r$\n"
  FileWrite $0 "}$\r$\n"
  FileClose $0
  nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$TEMP\buska-carry-saves.ps1"'
  Delete "$TEMP\buska-carry-saves.ps1"

  ; Size of the files this installer ships, in KB. Measuring $INSTDIR instead
  ; would walk every runtime, mod and cache the user keeps there, which takes
  ; minutes on an upgrade and delays the shortcuts and registry entries below.
  SectionGetSize ${SecInstall} $0

  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "${PUBLISHER}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "${WEBSITE}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "HelpLink" "${WEBSITE}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\vodka-launcher.exe,0"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" $0

  ; Start Menu and Desktop shortcuts (WorkingDirectory = $INSTDIR)
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\vodka-launcher.exe" "" "$INSTDIR\vodka-launcher.exe" 0
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortCut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\vodka-launcher.exe" "" "$INSTDIR\vodka-launcher.exe" 0
SectionEnd

Section "Uninstall"
  ; Remove shortcuts
  Delete "$DESKTOP\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"

  ; Remove only files/folders installed by VODKA (preserve user files if any)
  !include "${UNINSTALL_FILES}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR\shader-replace"
  RMDir "$INSTDIR\scripts"
  RMDir "$INSTDIR\linux"
  RMDir "$INSTDIR\licenses"
  RMDir "$INSTDIR"

  ; Clean registry entries
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
  DeleteRegKey HKCU "${APP_KEY}"
SectionEnd
