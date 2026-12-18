; This include is compiled into both Windows installers, never into the
; uninstaller. Beta 1's uninstaller recursively removes the entire install
; directory even with --updated /KEEP_APP_DATA. Only the *new installer*
; can protect Beta 1 users. Keep absolute paths stable for .venv and jobs.
Var studioData
Var studioPending
Var studioProtected

!macro studioError EN ZH
  ${If} $LANGUAGE == 2052
    MessageBox MB_OK|MB_ICONSTOP "${ZH}" /SD IDOK
  ${Else}
    MessageBox MB_OK|MB_ICONSTOP "${EN}" /SD IDOK
  ${EndIf}
  SetErrorLevel 2
  Abort
!macroend

; Input $0. Return 0 for missing or 1 for a directory in $1. A failed
; access check is not evidence that the old uninstaller has nothing to delete.
Function studioProbe
  System::Call 'kernel32::GetFileAttributesW(w r0)i.r1 ?e'
  Pop $2
  ${If} $1 == -1
    ${If} $2 == 2
    ${OrIf} $2 == 3
      StrCpy $1 0
      Return
    ${EndIf}
  ${Else}
    IntOp $1 $1 & 0x410 ; directory / reparse point
    ${If} $1 = 16
      StrCpy $1 1
      Return
    ${EndIf}
  ${EndIf}
  !insertmacro studioError "Cannot safely access $0. Installation stopped." "无法安全访问 $0。安装已停止，请检查权限和目录类型。"
FunctionEnd

; Don't let a different /D or an install-mode change silently discard
; another installation. Older builds also use UninstallString as a fallback.
!macro studioCheckLocation ROOT
  ReadRegStr $3 ${ROOT} "${INSTALL_REGISTRY_KEY}" "InstallLocation"
  ReadRegStr $4 ${ROOT} "${UNINSTALL_REGISTRY_KEY}" "UninstallString"
  ${If} $3 == ""
  ${AndIf} $4 != ""
    !insertmacro studioError "Cannot determine the old install folder. Installation stopped." "无法确定旧版安装目录，已停止安装以保护原有数据。"
  ${EndIf}
  ${If} $3 != ""
    GetFullPathName $3 "$3\."
    ${If} $3 != $INSTDIR
      StrCpy $0 "$3\data"
      Call studioProbe
      StrCpy $5 $1
      StrCpy $0 "$3.upgrade-data-${APP_GUID}"
      Call studioProbe
      ${If} $1 == 1
      ${OrIf} $5 == 1
        !insertmacro studioError "To keep your data, use the original installation folder and user scope: $3" "为保留模型、环境和设置，请使用原来的安装范围和目录：$3"
      ${EndIf}
    ${EndIf}
  ${EndIf}
!macroend

Function studioRestore
  ${If} $studioProtected != 1
    Return
  ${EndIf}
  CreateDirectory "$INSTDIR"
  ; MoveFileW never overwrites a new data directory or falls back to
  ; copying a multi-GB model across volumes.
  StrCpy $0 "$studioPending"
  StrCpy $1 "$studioData"
  System::Call 'kernel32::MoveFileW(w r0, w r1)i.r2'
  ${If} $2 != 0
    StrCpy $studioProtected 0
  ${EndIf}
FunctionEnd

Function studioPrepare
  ; A trailing backslash would put the protected folder INSIDE the
  ; installation tree. Canonicalize /D as well as interactive paths.
  GetFullPathName $INSTDIR "$INSTDIR\."
  StrCpy $0 $INSTDIR 1 -1
  ${If} $INSTDIR == ""
  ${OrIf} $0 == "\"
    !insertmacro studioError "Invalid installation folder." "安装目录无效。"
  ${EndIf}
  !insertmacro studioCheckLocation SHELL_CONTEXT
  ${If} $installMode == "all"
    !insertmacro studioCheckLocation HKEY_CURRENT_USER
  ${EndIf}

  StrCpy $studioData "$INSTDIR\data"
  StrCpy $studioPending "$INSTDIR.upgrade-data-${APP_GUID}"
  StrCpy $0 $studioData
  Call studioProbe
  StrCpy $3 $1
  StrCpy $0 $studioPending
  Call studioProbe
  ${If} $1 == 1
    ${If} $3 == 1
      !insertmacro studioError "Two data folders found. Neither was changed. Check $studioData and $studioPending." "检测到两份数据，已停止安装。请先核对 $studioData 和 $studioPending，两份均已保留。"
    ${EndIf}
    ; Recover after a power failure, even if the old registration is gone.
    StrCpy $studioProtected 1
    Return
  ${EndIf}
  ${If} $3 == 0
    Return
  ${EndIf}

  ; This section runs before electron-builder's own process check. An open
  ; tray app must not recreate data while its original folder is parked.
  ${nsProcess::FindProcess} "${APP_EXECUTABLE_FILENAME}" $0
  ${If} $0 == 0
    !insertmacro studioError "Exit the application, including the tray icon, and run the installer again." "请先退出程序（包括系统托盘中的程序），再运行安装包。原数据未修改。"
  ${EndIf}
  StrCpy $0 "$studioData"
  StrCpy $1 "$studioPending"
  System::Call 'kernel32::MoveFileW(w r0, w r1)i.r2'
  ${If} $2 == 0
    !insertmacro studioError "Cannot protect $studioData. Close programs using it and retry." "无法保护 $studioData。请关闭占用文件的程序并检查权限后重试，旧版未卸载。"
  ${EndIf}
  StrCpy $studioProtected 1
FunctionEnd

; customHeader expands after the template imports but before Section "install".
; A section runs only when installation starts, including /S. The outer
; non-admin process of a silent all-users upgrade only performs elevation.
Section "-Protect existing data"
  ${If} $hasPerMachineInstallation == "1"
  ${AndIf} ${Silent}
  ${AndIfNot} ${UAC_IsAdmin}
    ; The elevated process will prepare the actual destination.
  ${Else}
    Call studioPrepare
  ${EndIf}
SectionEnd

Function studioFinish
  Call studioRestore
  ${If} $studioProtected == 1
    !insertmacro studioError "Data remains safe at $studioPending. Close the application and rerun this installer in the same folder." "原数据保留在 $studioPending。请退出程序，检查目录权限后在同一位置重新运行安装包。"
  ${EndIf}
FunctionEnd

; The stock failure path calls Quit, bypassing .onInstFailed and, in
; silent mode, .onGUIEnd. Restore before returning from the last legacy
; uninstall, so even a later failure extracting the new files is safe.
!macro studioCheckUninstall
  ${If} ${Errors}
  ${OrIf} $R0 != 0
    Call studioFinish
    !insertmacro studioError "Unable to remove the previous version. Close the application and retry. Your data is retained." "旧版卸载失败，原数据已保留。请关闭占用文件的程序后重试。"
  ${EndIf}
!macroend

!macro customUnInstallCheck
  !insertmacro studioCheckUninstall
  ${If} $installMode != "all"
    Call studioFinish
  ${EndIf}
!macroend

!macro customUnInstallCheckCurrentUser
  !insertmacro studioCheckUninstall
  Call studioFinish
!macroend

!macro customInstall
  Call studioFinish
!macroend

Function .onInstFailed
  Call studioRestore
FunctionEnd

Function .onGUIEnd
  Call studioRestore
FunctionEnd
