Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
appDir = fso.GetParentFolderName(WScript.ScriptFullName)
localApp = shell.ExpandEnvironmentStrings("%LOCALAPPDATA%")
dataDir = localApp & "\OmniEdge-Nexus\Data"
pyExe = appDir & "\python\pythonw.exe"
If Not fso.FileExists(pyExe) Then
    pyExe = appDir & "\python\python.exe"
End If
shell.CurrentDirectory = appDir
cmd = Chr(34) & pyExe & Chr(34) & " -m cli.main --desktop --data-dir " & Chr(34) & dataDir & Chr(34)
cmd = cmd & " --models-dir " & Chr(34) & localApp & "\OmniEdge-Nexus\Models" & Chr(34)
shell.Run cmd, 0, False
