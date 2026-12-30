; PaperTranslator v2 Simplified Chinese overlay for Inno Setup 6
; Layered on top of `compiler:Default.isl` so all Inno Setup 6.x message keys remain valid.

[LangOptions]
LanguageName=简体中文
LanguageID=$0804
LanguageCodePage=0

[Messages]
; *** Application titles
SetupAppTitle=安装
SetupWindowTitle=安装 - %1
UninstallAppTitle=卸载
UninstallAppFullTitle=卸载 %1

; *** Startup questions (PrivilegesRequiredOverridesAllowed=dialog)
PrivilegesRequiredOverrideTitle=选择安装模式
PrivilegesRequiredOverrideInstruction=选择安装模式
PrivilegesRequiredOverrideText1=%1 可以为所有用户安装（需要管理员权限），或仅为当前用户安装。
PrivilegesRequiredOverrideText2=%1 可以仅为当前用户安装，或为所有用户安装（需要管理员权限）。
PrivilegesRequiredOverrideAllUsers=为所有用户安装(&A)
PrivilegesRequiredOverrideAllUsersRecommended=为所有用户安装(&A)（推荐）
PrivilegesRequiredOverrideCurrentUser=仅为我安装(&M)
PrivilegesRequiredOverrideCurrentUserRecommended=仅为我安装(&M)（推荐）

; *** Common buttons
ButtonBack=< 上一步(&B)
ButtonNext=下一步(&N) >
ButtonInstall=安装(&I)
ButtonOK=确定
ButtonCancel=取消
ButtonYes=是(&Y)
ButtonYesToAll=全是(&A)
ButtonNo=否(&N)
ButtonNoToAll=全否(&O)
ButtonFinish=完成(&F)
ButtonBrowse=浏览(&B)...
ButtonWizardBrowse=浏览(&R)...
ButtonNewFolder=新建文件夹(&M)

; *** Welcome page
WelcomeLabel1=欢迎使用 [name] 安装向导
WelcomeLabel2=即将安装 [name/ver] 到您的计算机。%n%n建议您在继续之前关闭其他正在运行的应用程序。
ClickNext=点击“下一步”继续，或点击“取消”退出安装。

; *** Select Destination Location page
WizardSelectDir=选择目标位置
SelectDirDesc=您想将 [name] 安装到哪里？
SelectDirLabel3=安装程序将把 [name] 安装到以下文件夹中。
SelectDirBrowseLabel=若要继续，请点击“下一步”。若要选择其他文件夹，请点击“浏览”。
DiskSpaceGBLabel=至少需要 [gb] GB 可用磁盘空间。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁盘空间。

; *** Select Start Menu Folder page
WizardSelectProgramGroup=选择开始菜单文件夹
SelectStartMenuFolderDesc=安装程序应在哪里创建程序快捷方式？
SelectStartMenuFolderLabel3=安装程序将在以下开始菜单文件夹中创建快捷方式。
SelectStartMenuFolderBrowseLabel=若要继续，请点击“下一步”。若要选择其他文件夹，请点击“浏览”。
NoIconsCheck=不创建开始菜单文件夹(&D)

; *** Select Additional Tasks page
WizardSelectTasks=选择附加任务
SelectTasksDesc=您希望执行哪些附加任务？
SelectTasksLabel2=请选择在安装 [name] 时希望执行的附加任务，然后点击“下一步”。

; *** Ready to Install page
WizardReady=准备安装
ReadyLabel1=安装程序现已准备好将 [name] 安装到您的计算机。
ReadyLabel2a=点击“安装”开始安装，或点击“上一步”查看和修改设置。
ReadyLabel2b=点击“安装”开始安装。
ReadyMemoDir=目标位置：
ReadyMemoGroup=开始菜单文件夹：
ReadyMemoTasks=附加任务：

; *** Installing page
WizardInstalling=正在安装
InstallingLabel=正在将 [name] 安装到您的计算机，请稍候...
StatusExtractFiles=正在解压文件...
StatusCreateIcons=正在创建快捷方式...
StatusCreateIniEntries=正在创建配置项...
StatusCreateRegistryEntries=正在写入注册表项...
StatusRunProgram=正在完成安装...
StatusRollback=正在回滚更改...

; *** Finished page
FinishedHeadingLabel=[name] 安装完成
FinishedLabelNoIcons=安装程序已完成 [name] 的安装。
FinishedLabel=安装程序已完成 [name] 的安装。您可以通过开始菜单或桌面快捷方式启动应用。
ClickFinish=点击“完成”退出安装向导。

; *** Uninstaller messages
ConfirmUninstall=您确定要卸载 %1 及其程序文件吗？（用户数据目录 %%LOCALAPPDATA%%\PaperTranslator 将被保留）
UninstallStatusLabel=正在从您的计算机中移除 %1，请稍候...
UninstalledAll=已成功从您的计算机中移除 %1。
UninstalledMost=已完成 %1 的卸载。部分文件或目录未能自动移除，您可以手动删除。

[CustomMessages]
AdditionalIcons=附加快捷方式：
CreateDesktopIcon=创建桌面快捷方式(&D)
LaunchProgram=启动 %1
UninstallProgram=卸载 %1
