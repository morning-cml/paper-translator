; PaperTranslator v2 - Inno Setup 6 Windows Installer Script
;
; Builds a single self-contained ASCII Windows installer:
;   dist\PaperTranslator-<AppVersion>-Setup.exe
;
; Key guarantees:
; - Per-user non-admin installation by default (`PrivilegesRequired=lowest`), with optional
;   all-users elevation dialog (`PrivilegesRequiredOverridesAllowed=dialog`).
; - Bundles the PyInstaller --onedir output (`dist\pyinstaller\PaperTranslator\*`).
; - Clean uninstaller removes ONLY installed program files and shortcuts, preserving user
;   data (SQLite DB, glossaries, TM, outputs, config, logs) under `%LOCALAPPDATA%\PaperTranslator`.
; - Supports both Simplified Chinese and English wizard UI without relying on external
;   unofficial Inno Setup compiler language files.

#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif

#ifndef SourceDistDir
  #define SourceDistDir "..\dist\pyinstaller\PaperTranslator"
#endif

#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

#define AppName "PaperTranslator"
#define AppDisplayName "PaperTranslator v2"
#define AppPublisher "PaperTranslator"
#define AppURL "https://github.com/morning-cml/paper-translator"
#define AppExeName "PaperTranslator.exe"

[Setup]
AppId={{8F6A2E51-9B4C-4F1D-A7C3-2D8E6B4F9A21}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppDisplayName} ({#AppVersion})
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
#if VER >= 0x06030000
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#else
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
#endif
OutputDir={#OutputDir}
OutputBaseFilename=PaperTranslator-{#AppVersion}-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=yes
DisableProgramGroupPage=auto
CloseApplications=yes
RestartApplications=no
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppDisplayName} ({#AppVersion})

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Default.isl,languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
chinesesimplified.BrowserMode=浏览器模式
english.BrowserMode=Browser Mode
chinesesimplified.AppComment=启动 PaperTranslator v2 科研论文翻译工作台
english.AppComment=Launch PaperTranslator v2 Academic Translation Workbench
chinesesimplified.BrowserModeComment=在默认浏览器中启动 PaperTranslator v2 工作台
english.BrowserModeComment=Launch PaperTranslator v2 Workbench in your default browser

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Comment: "{cm:AppComment}"
Name: "{group}\{#AppName} ({cm:BrowserMode})"; Filename: "{app}\{#AppExeName}"; Parameters: "--browser"; Comment: "{cm:BrowserModeComment}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon; Comment: "{cm:AppComment}"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

; NOTE: User data stored in `%LOCALAPPDATA%\PaperTranslator` (workbench.db, glossaries, TM,
; uploads, outputs, exports, logs) is intentionally NOT deleted on uninstall so user work
; and configuration are preserved across upgrades and reinstalls.
