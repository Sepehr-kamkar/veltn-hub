; Veltn-Core Windows NSIS Installer Script
Name "Veltn Core"
OutFile "Veltn-Core-Setup.exe"
InstallDir "$LOCALAPPDATA\VeltnCore"
Section "Install"
  SetOutPath "$INSTDIR"
  File /r "..\..\*.*"
  CreateShortCut "$DESKTOP\Veltn Core.lnk" "$INSTDIR\Start_Veltn.cmd"
SectionEnd
