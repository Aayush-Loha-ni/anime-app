; Anime Creator -- Inno Setup script.
; Build (needs Inno Setup 6 on the build machine):
;   installer\make_installer.ps1 -SetupExe
; or directly:
;   iscc installer\AnimeApp.iss /DSourceDir=<staging>\AnimeApp /DOutDir=<dist>
#ifndef SourceDir
  #define SourceDir "build\staging\AnimeApp"
#endif
#ifndef OutDir
  #define OutDir "dist"
#endif
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{7E3A1C4E-9B2D-4A61-8F0E-2C5D6B7A8010}
AppName=Anime Creator
AppVersion={#AppVersion}
AppPublisher=Anime Creator
LicenseFile=..\LICENSE
DefaultDirName={localappdata}\Programs\AnimeApp
DefaultGroupName=Anime Creator
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=AnimeApp-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=Anime Creator

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
#ifdef HasTauriExe
Name: "{autoprograms}\Anime Creator"; Filename: "{app}\AnimeCreator.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Anime Creator"; Filename: "{app}\AnimeCreator.exe"; WorkingDir: "{app}"
#else
Name: "{autoprograms}\Anime Creator"; Filename: "{app}\run_app_desktop.bat"; WorkingDir: "{app}"
Name: "{autodesktop}\Anime Creator"; Filename: "{app}\run_app_desktop.bat"; WorkingDir: "{app}"
#endif

[UninstallDelete]
; Only the regenerable dependency tree (GBs). User data under {app}
; (chapters/videos/config.json/jobs) is deliberately NOT deleted.
Type: filesandordirs; Name: "{app}\.venv"

[Run]
; Dependency install needs a console and may take minutes (TTS stack much
; longer) -- opt-in, off by default, never run silently. The install
; entries deliberately omit "nowait": with it, ticking both Install and
; Launch started run_app.bat before .venv existed and it failed at once.
; Waiting keeps the wizard on the finish page while pip's console shows
; progress, and guarantees the order Install -> Launch.
Filename: "{app}\install.bat"; Parameters: "--no-pause"; \
  Description: "Install dependencies now (recommended; add --tts later for voice)"; \
  Flags: postinstall skipifsilent unchecked
Filename: "{app}\install.bat"; Parameters: "--tts --no-pause"; \
  Description: "Install dependencies + TTS voice stack (several GB)"; \
  Flags: postinstall skipifsilent unchecked
#ifdef HasTauriExe
Filename: "{app}\AnimeCreator.exe"; \
  Description: "Launch Anime Creator"; Flags: nowait postinstall skipifsilent unchecked
#else
Filename: "{app}\run_app_desktop.bat"; \
  Description: "Launch Anime Creator"; Flags: nowait postinstall skipifsilent unchecked
#endif
