; OmniEdge-Nexus — Per-User Windows 11 x64 Single-Screen NSIS Installer (AV-Clean: direct pythonw.exe, no VBS/wscript, zlib, PE version info)
!include "MUI2.nsh"
!include "nsDialogs.nsh"
!include "LogicLib.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "3.8.4"
!endif
!define APP_NAME "OmniEdge-Nexus"
!define PUBLISHER "OmniEdge-Nexus"
!define DEFAULT_INSTALL_DIR "$LOCALAPPDATA\OmniEdge-Nexus\App"
!define DATA_DIR "$LOCALAPPDATA\OmniEdge-Nexus\Data"
!define MODELS_DIR "$LOCALAPPDATA\OmniEdge-Nexus\Models"
!define LOGS_DIR "$LOCALAPPDATA\OmniEdge-Nexus\Logs"
!define WORKSPACES_DIR "$DOCUMENTS\OmniEdge-Nexus\Workspaces"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "OmniEdge-Nexus-Setup.exe"
InstallDir "${DEFAULT_INSTALL_DIR}"
RequestExecutionLevel user
SetCompressor zlib

VIProductVersion "${APP_VERSION}.0"
VIAddVersionKey "ProductName" "${APP_NAME}"
VIAddVersionKey "CompanyName" "${PUBLISHER}"
VIAddVersionKey "FileDescription" "${APP_NAME} Local AI Workstation Setup"
VIAddVersionKey "FileVersion" "${APP_VERSION}.0"
VIAddVersionKey "ProductVersion" "${APP_VERSION}"

Var Dialog
Var chkAdvanced
Var txtInstallDir
Var txtModelChoice
Var lblAdvancedPath
Var lblAdvancedModel

Page custom SingleScreenSetupPage SingleScreenSetupLeave
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Function SingleScreenSetupPage
  !insertmacro MUI_HEADER_TEXT "Install & Run ${APP_NAME} ${APP_VERSION}" "One-click per-user local AI setup (no terminal or admin rights required)."
  nsDialogs::Create 1018
  Pop $Dialog
  ${If} $Dialog == error
    Abort
  ${EndIf}

  ${NSD_CreateLabel} 0 0 100% 24u "Recommended Local Model: Qwen 2.5 14B Instruct (Q4_K_M) for RTX 5070 Ti 16GB / 48GB RAM."
  Pop $0
  ${NSD_CreateLabel} 0 26u 100% 24u "Estimated Download Size: ~8.99 GB | Peak Free Space Required: ~18.5 GB (Install & Run authorizes download)."
  Pop $0

  ${NSD_CreateCheckBox} 0 56u 100% 14u "Advanced (Install Path, Model Choice, & Runtime Settings)"
  Pop $chkAdvanced
  ${NSD_OnClick} $chkAdvanced ToggleAdvanced

  ${NSD_CreateLabel} 0 74u 30% 12u "Install Folder:"
  Pop $lblAdvancedPath
  ${NSD_CreateText} 32% 72u 68% 14u "$INSTDIR"
  Pop $txtInstallDir

  ${NSD_CreateLabel} 0 92u 30% 12u "Model Profile:"
  Pop $lblAdvancedModel
  ${NSD_CreateText} 32% 90u 68% 14u "qwen2.5:14b-instruct-q4_K_M"
  Pop $txtModelChoice

  ShowWindow $lblAdvancedPath ${SW_HIDE}
  ShowWindow $txtInstallDir ${SW_HIDE}
  ShowWindow $lblAdvancedModel ${SW_HIDE}
  ShowWindow $txtModelChoice ${SW_HIDE}
  nsDialogs::Show
FunctionEnd

Function ToggleAdvanced
  ${NSD_GetState} $chkAdvanced $0
  ${If} $0 == ${BST_CHECKED}
    ShowWindow $lblAdvancedPath ${SW_SHOW}
    ShowWindow $txtInstallDir ${SW_SHOW}
    ShowWindow $lblAdvancedModel ${SW_SHOW}
    ShowWindow $txtModelChoice ${SW_SHOW}
  ${Else}
    ShowWindow $lblAdvancedPath ${SW_HIDE}
    ShowWindow $txtInstallDir ${SW_HIDE}
    ShowWindow $lblAdvancedModel ${SW_HIDE}
    ShowWindow $txtModelChoice ${SW_HIDE}
  ${EndIf}
FunctionEnd

Function SingleScreenSetupLeave
  ${NSD_GetText} $txtInstallDir $INSTDIR
FunctionEnd

Section "Install & Run" SecMain
  SetOutPath "$INSTDIR"
  File /r "staging_app\*.*"

  CreateDirectory "${DATA_DIR}"
  CreateDirectory "${MODELS_DIR}"
  CreateDirectory "${LOGS_DIR}"
  CreateDirectory "${WORKSPACES_DIR}"

  ; Launch signed pythonw.exe directly (no VBS/wscript.exe or PowerShell)
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" \
    "$INSTDIR\python\pythonw.exe" "-m cli.main --desktop --data-dir $\"${DATA_DIR}$\"" "" 0

  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "DisplayName" "${APP_NAME} ${APP_VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "Publisher" "${PUBLISHER}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  SetOutPath "$INSTDIR"
  Exec "$\"$INSTDIR\python\pythonw.exe$\" -m cli.main --desktop --data-dir $\"${DATA_DIR}$\""
SectionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_NAME}"
SectionEnd
