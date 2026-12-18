; AI Subtitle Studio - force the install directory to end with an
; "ai-subtitle-studio" subfolder when the user picks a custom location in the
; assisted installer (selecting D:\ or C:\Program Files (x86)\ must not
; scatter app files into that directory).
;
; How this hooks into electron-builder (verified against app-builder-lib 26.x
; templates):
;   * electron-builder's own sanitize (instFilesPre in assistedInstaller.nsh)
;     already appends ${APP_FILENAME} after the directory page, but uses a
;     case-SENSITIVE substring match (${StrContains}): a user-typed
;     D:\AI-SUBTITLE-STUDIO would get a duplicate suffix appended. This
;     include replaces that check with a lowercase suffix comparison.
;   * electron-builder passes -DallowToChangeInstallationDirectory, and the
;     template's whole "directory page + built-in sanitize" block is guarded
;     by that define. We !undef it here (this file is injected via
;     build.nsis.include, ahead of installer.nsi) and re-emit the directory
;     page through the documented customPageAfterChangeDir hook, which the
;     template inserts at the same position in the page flow: install-mode
;     page -> directory page -> instfiles page.
;   * skipPageIfUpdated keeps the template's original semantics (the
;     directory page is skipped on upgrade installs).
;   * The real check hangs off the instfiles-page PRE callback, exactly where
;     the template puts its own sanitize (the template comments note that a
;     directory-page LEAVE callback cannot see the final $INSTDIR).
;
; NOTE: keep this file pure ASCII. makensis reads !included files with the
; system ANSI codepage (not -INPUTCHARSET), so any non-ASCII byte here fails
; the build with "Bad text encoding".

!undef allowToChangeInstallationDirectory

!ifndef BUILD_UNINSTALLER
  !define STUDIO_UPGRADE_FILE "${__FILEDIR__}\nsis-upgrade.nsh"
  !macro customHeader
    !include /CHARSET=UTF8 "${STUDIO_UPGRADE_FILE}"
  !macroend
!endif

!macro customPageAfterChangeDir
  !insertmacro skipPageIfUpdated
  !insertmacro MUI_PAGE_DIRECTORY

  !define MUI_PAGE_CUSTOMFUNCTION_PRE aiSubtitleStudioDirAppend
  Function aiSubtitleStudioDirAppend
    ; Lowercase a copy of $INSTDIR (CharLowerBuffA lowercases in place),
    ; then compare the trailing path component case-insensitively.
    StrCpy $0 $INSTDIR
    StrLen $1 $0
    System::Call "user32::CharLowerBuffA(t r0r0, i r1)i"
    ; Last 19 chars equal to "\ai-subtitle-studio" (any case) -> already ok.
    StrCpy $2 $0 19 -19
    StrCmp $2 "\ai-subtitle-studio" ai_subtitle_dir_append_done
    StrCmp $0 "ai-subtitle-studio" ai_subtitle_dir_append_done
    StrCpy $INSTDIR "$INSTDIR\ai-subtitle-studio"
  ai_subtitle_dir_append_done:
  FunctionEnd
!macroend
