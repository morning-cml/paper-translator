# PaperTranslator v2

面向中国科研工作者的**本机桌面高精度论文翻译与双栏交互精修工作台**。

围绕统一的 **Canonical Document IR（规范文档中间表示）**，同时打通 **arXiv / LaTeX 源码级重编译**、**无源码 PDF 深度理解与 HarfBuzz 富文本排印**、以及 **DOCX / PPTX / EPUB / Markdown / HTML / SRT 多格式统一接入**三条轨道，共享学术级四阶段翻译大脑、SQLite 翻译记忆库、内置方向感知术语库与双栏同步校对工作台。

---

## v1 → v2 升级亮点

| 维度 | v1（旧版） | v2（新版） |
|---|---|---|
| **文档抽象** | 扁平纯文本 `Block` 列表 | 统一树形 **Canonical Document IR**，保留章节树、三线表网格与行内富文本样式/公式/引用/链接 |
| **arXiv / LaTeX 轨道** | 无源码编译，仅能切 PDF | **Track A 源码级编译**：AST 保护公式/宏/引用 + `xeCJK`/`ctex` 注入 + TeX Live 沙箱编译 + 单段错误自愈 + SyncTeX 双向定位 |
| **无源码 PDF 排印** | 固定双栏逻辑 + 单语字体（韩语缺字、西文测宽漂移） | **Track B 深度排印**：任意多栏 + 三线表重构 + **HarfBuzz 静态多语种回退**（中/日/韩/英/俄/数学零缺字）+ 原生旋转页 + 两遍法 100% 保留目录/跨页链接 + 流式双语 PDF/HTML + 可选 VLM 增强 |
| **翻译大脑与持久化** | 同步请求 + 单文件 JSON 缓存 | **AsyncIO 异步四阶段大脑**（画像→术语抽取/先审后译→滑窗翻译→质检/Critic）+ **SQLite WAL/FTS5** 模糊翻译记忆库、方向感知术语库（内置 183 条 CS 术语）与 Token 费用台账 |
| **交互与精修** | 整篇重跑，难以微调单段 | **双栏同步桌面工作台（WebView2 / 浏览器）**：点击段落手动精修锁定或换模型重译，触发**单页亚秒级局部回写 PDF** |
| **多格式与安全** | 基础文档支持，本地端口防护较弱 | 统一支持 DOCX / PPTX / EPUB / Markdown / HTML / SRT；`127.0.0.1` + Host/Origin/随机 Token + 路径白名单 + 原子落盘 |

> **v1 老用户原地升级说明**：历史 v1.x 代码已完整保留在 [v1 分支](https://github.com/morning-cml/paper-translator/tree/v1) 与 `v1-final` / `v1.4.1` 标签中。v2 使用独立的 `data/workbench.db` 存储与隔离环境（`.venv` 或 Conda `paper-workbench`），无需改动系统 Python 或旧版文件；历史自定义术语 CSV 可直接在工作台「术语库 & TM」抽屉中一键导入，工作台亦已内置去重后的 183 条 CS 基础术语表。

---

## 快速安装与启动（Windows）

### 方式 A：单文件安装包（推荐，**零环境依赖，双击即用**）

从 GitHub [Releases](https://github.com/morning-cml/paper-translator/releases) 下载 `PaperTranslator-2.0.0-Setup.exe`：

1. **双击安装**：无需安装 Python、Conda 或 Node.js；默认当前用户安装（无需管理员权限，亦可在向导中切换为所有用户安装），支持中/英文向导，自动创建开始菜单（桌面版 + 浏览器模式）与可选桌面快捷方式。
2. **启动工作台**：点击开始菜单或桌面图标启动 **PaperTranslator**，在右上角「设置」中填写 LLM API Key 即可开始翻译。
3. **数据隔离与升级安全**：所有用户数据（SQLite 数据库、术语库、翻译记忆库、译文成品与滚动日志 `logs/workbench.log`）默认保存在 `%LOCALAPPDATA%\PaperTranslator`，即使安装到只读 `Program Files` 也可正常运行，卸载或升级时自动保留用户数据。
   - **便携模式**：在 `PaperTranslator.exe` 同级目录放置空文件 `portable.flag`，数据将自动改写到 `<程序目录>\data`；也可通过环境变量 `PAPER_TRANSLATOR_DATA_DIR` 指定自定义数据目录。

### 方式 B：从源码运行或本地打包 EXE

适合开发者或希望自定义环境的用户（`scripts\setup.ps1` 自动创建隔离 `.venv` 或 Conda `paper-workbench` 环境，严格拒绝 MSYS2 / Conda `base` / 系统 Python 及全局 npm）：

```powershell
# 1. 克隆仓库并进入目录
git clone https://github.com/morning-cml/paper-translator.git
cd paper-translator

# 2. 一键安装隔离后端依赖并构建前端（开发者可加 -Dev 安装 pytest/ruff）
.\scripts\setup.ps1

# 3. 启动桌面工作台
.\scripts\run_workbench.ps1

# （可选）本地构建独立 EXE（dist\pyinstaller\PaperTranslator\PaperTranslator.exe）
# 若本机已安装 Inno Setup 6，将同步生成单文件安装包 dist\PaperTranslator-2.0.0-Setup.exe
.\scripts\run_python.ps1 -m pip install -e ".\backend[build]"
.\scripts\build_exe.ps1
```

其他常用启动与检查参数：

```powershell
.\scripts\run_workbench.ps1 --browser   # 在默认浏览器中打开工作台
.\scripts\run_workbench.ps1 --headless  # 仅运行本地 API 服务
.\scripts\run_workbench.ps1 --check     # 自动化启动、安全门禁与生命周期自检
.\scripts\run_diagnose.ps1              # 一键环境、字体、安全与可选能力体检
.\scripts\setup.ps1 -CheckOnly          # 仅预检将选择的环境与步骤，不改动本机任何文件
```

---

## 环境依赖矩阵（必需 vs 可选）

| 组件 | 是否必需 | 说明 |
|---|---|---|
| **Windows 10/11 (x64)** | **必需** | 使用 Release 单文件安装包 `PaperTranslator-2.0.0-Setup.exe` 时**无需**额外安装 Python 或 Node.js |
| **Python 3.11+** 或 **Miniconda / Anaconda** | **仅源码运行时需要** | `setup.ps1` 自动建立隔离 `.venv` 或 Conda `paper-workbench` 环境（自动避开 MSYS2 与 Microsoft Store 占位桩） |
| **Node.js 18+**（推荐 22 LTS） | **仅源码构建前端时需要** | 安装包与 Release 压缩包均已内置预构建 `frontend/dist/` |
| **TeX Live 2026**（`xelatex` / `lualatex` / `latexmk` / `synctex`） | **可选** | 仅 **Track A（arXiv / LaTeX 源码编译）** 需要；不安装 TeX Live 时，**Track B（PDF）** 与 **Track C（DOCX/PPTX/EPUB/MD/HTML/SRT）** 全部功能正常工作 |
| **Microsoft Edge WebView2 运行时** | **可选** | Windows 10/11 通常已自带；若缺失，可从开始菜单启动「浏览器模式」或传参 `--browser` |
| **DocLayout-YOLO ONNX 模型**（`<数据目录>/models/doclayout_yolo_docstructbench_imgsz1024.onnx`） | **可选** | 放入后增强复杂学术版面检测；未放置时自动无损回退至内置多信号几何版面分析器 |
| **静态思源字体**（`<数据目录>/fonts/`） | **可选** | 未放置时自动使用 Windows 内置静态字体（宋体/黑体/楷体/Yu Gothic/Malgun Gothic/Times/Consolas），中/日/韩/英/俄/数学符号零缺字 |
| **VLM 视觉大模型 API** | **可选（默认关闭）** | 仅用于极复杂表格、扫描公式与图内文字高清裁图增强，失败自动无损回退 |

---

## 核心特性

### 1. 三轨解析与高保真输出
- **Track A · arXiv / LaTeX 源码级出版编译（`backend/app/tracks/latex/`）**
  - 直接输入 arXiv ID/链接、源码压缩包（`.tar.gz`/`.zip`）或本地 `.tex` 工程。
  - AST 级精准保护公式、自定义宏、引用标签、代码块与导言区；自动注入 `xeCJK` / `ctex` / `fontspec` 多语种排版包，调用本机 TeX Live 在独立沙箱中重编译。
  - 支持编译日志行号回溯与**单段错误自愈**、**纯中文编译版 + 双语源码编译版**输出，以及 **SyncTeX 原文 ↔ 译文双向定位**。
- **Track B · 无源码 PDF 深度理解与专业排印（`backend/app/tracks/pdf/`）**
  - 融合多信号版面分析（支持可选 `DocLayout-YOLO` ONNX）、向量横线/列投影**三线表（booktabs）网格重构**、原生粗斜体/上下标/颜色/超链接提取、原生 0°/90°/180°/270° 旋转页支持与调优版 RapidOCR 扫描页识别。
  - 基于 **HarfBuzz（`uharfbuzz`）+ `fontTools`** 的静态多语种字体回退引擎，测宽与绘制 100% 同源，覆盖中/日/韩/英/俄/数学符号，零豆腐块缺字、零公式幽灵文字层污染。
  - **多形态输出**：原版保真替换 PDF、两遍法双语对照 PDF（左右/前后/上下，100% 保留目录书签与跨页超链接）、**流式自动分页双语阅读 PDF**、以及可切换阅读模式的**打印友好双语 HTML**。
- **Track C · 常用科研与办公多格式统一接入（`backend/app/tracks/formats/`）**
  - 支持 DOCX、PPTX、EPUB、Markdown、HTML、SRT 无损映射至同一 IR，保留图片、分页符、表格、嵌套代码块、链接与换行符风格，支持纯译文与双语输出。

### 2. 学术级四阶段翻译大脑与 SQLite 持久化（`backend/app/brain/`, `backend/app/db/`）
- **四阶段闭环**：① 文档画像与章节树大纲 → ② 全文术语与符号抽取（支持**先审核术语再开译**）→ ③ 章节路径 + 前后邻段滑窗 + 内联语义标签批量翻译 → ④ 多语种规则质检 + 可选 LLM Critic 二遍润色。
- **SQLite WAL + FTS5 存储（`data/workbench.db`）**：精确复合键 + FTS5 模糊匹配翻译记忆库（TM）、方向感知多领域术语库（内置 `backend/app/db/seed_cs_terms.csv`）、人工修改锁定覆盖（`user_locked`）、持久化任务队列/断点检查点与 Token 费用台账。

### 3. 交互式桌面科研工作台（`frontend/`, `desktop/`, `backend/app/api/`）
- React + TypeScript + Vite + 本地打包 PDF.js（零外网 CDN），提供任务队列与 SSE 实时进度、原文 ↔ 译文双栏同步预览、段落点击高亮联动。
- 支持点击任意段落**手动精修并锁定**、**换模型/加指令重译**，并触发**单页亚秒级局部回写 PDF**，无需整篇重绘。

---

## 常用脚本速查

| 脚本 | 用途 |
|---|---|
| `.\scripts\setup.ps1` | 一键通用安装（自动发现 Conda / Python 3.11+，支持 `-UseVenv` / `-Dev` / `-CheckOnly` / `-DryRun`） |
| `.\scripts\run_workbench.ps1` | 启动交互式桌面工作台（支持 `--browser` / `--headless` / `--check`） |
| `.\scripts\run_diagnose.ps1` | 一键全栈诊断（支持 `--strict` / `--json` / `--skip-live-test`，兼容 Windows GBK 控制台） |
| `.\scripts\build_frontend.ps1` | 自动发现 Node.js，执行 `tsc --noEmit` 并将前端构建至 `frontend/dist` |
| `.\scripts\run_pytest.ps1` | 在隔离环境中运行全量自动化单元测试、集成测试与安全测试（需 `-Dev` 依赖） |
| `.\scripts\run_ruff.ps1` | 对 `backend`、`desktop`、`eval`、`scripts` 执行 Ruff 代码规范检查 |
| `.\scripts\run_python.ps1` | 显式使用隔离 `.venv` 或 Conda `paper-workbench` 解释器运行任意 Python 脚本 |
| `.\scripts\build_exe.ps1` | 构建 PyInstaller `--onedir` 独立 EXE（`dist\pyinstaller\PaperTranslator\PaperTranslator.exe`）、运行冻结自检，并在本机有 Inno Setup 6 时编译 `Setup.exe` |
| `.\scripts\package_local.ps1` | 生成含预构建 `frontend/dist` 与 `RELEASE_QUICKSTART.txt` 的清洁源码分发包到 `dist/`（支持 `-Zip` / `-BuildFrontend`） |
| `.\scripts\run_python.ps1 eval\stress_100p.py` | 运行 100+ 页大文档性能、内存与句柄压测 |
| `.\scripts\run_python.ps1 scripts\probe_env.py --strict` | 检测 M0–M5 各里程碑环境就绪状态 |

---

## 模型与可选 VLM 配置

配置按分层优先级生效：**运行时显式参数 > SQLite 数据库 > `data/config.json` > 环境变量 > 默认值**（配置文件中的空字符串 `""` 绝不会覆盖已设置的环境变量）。

常用环境变量：
- **主翻译模型**：`PAPER_TRANSLATOR_PROVIDER`、`PAPER_TRANSLATOR_API_KEY`（或各厂商专用变量 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`MOONSHOT_API_KEY`、`DASHSCOPE_API_KEY`）、`PAPER_TRANSLATOR_BASE_URL`、`PAPER_TRANSLATOR_MODEL`
- **可选 VLM 视觉模型（默认关闭）**：`PAPER_TRANSLATOR_VLM_PROVIDER`、`PAPER_TRANSLATOR_VLM_API_KEY`、`PAPER_TRANSLATOR_VLM_BASE_URL`、`PAPER_TRANSLATOR_VLM_MODEL`
  - 跨厂商或跨主机切换时自动隔离凭证，绝不将主厂商的 `api_key` 泄露给其他厂商端点。
- **可选工具路径覆盖**：`PAPER_TRANSLATOR_DATA_DIR`、`PAPER_WORKBENCH_PYTHON`、`PAPER_WORKBENCH_NODE_DIR`、`PAPER_TRANSLATOR_TEXLIVE_BIN`、`PAPER_TRANSLATOR_YOLO_MODEL`、`PAPER_TRANSLATOR_FONT_DIR`

---

## 安全与可靠性设计

- **仅监听本地回环**：严格绑定 `127.0.0.1`，通过 `socket.bind()` 循环重试自动避开 Windows Hyper-V / WinNAT 排除端口。
- **防 DNS 重绑定与跨站攻击**：强校验大小写不敏感 `Host`（含精确端口）、`Origin`、`Sec-Fetch-Site`，拦截 `text/plain` 简单请求，并要求每次启动随机生成的 256-bit `X-Workbench-Token` 与 `HttpOnly; SameSite=Strict` 会话 Cookie。
- **严格路径白名单**：拦截路径穿越、UNC 路径、NTFS 备用数据流（ADS）与可执行后缀；打开文件所在目录绝不执行目标文件。
- **原子落盘与隐私隔离**：所有 PDF、HTML、IR JSON、配置与数据库均采用原子写入（`.part` + `fsync` + `os.replace`）；数据库、缓存、用户文档、私有评测集与模型权重统一存放在 `.gitignore` 忽略的 `data/` 与 `benchmarks/private/` 下。

---

## 设计与工程文档

- 开发规范与环境隔离约束：[AGENTS.md](AGENTS.md)
- 总体架构与分阶段蓝图：[docs/V2_BLUEPRINT.md](docs/V2_BLUEPRINT.md)
- v1 实战避坑录与黄金基准：[docs/V1_LESSONS_AND_BENCHMARKS.md](docs/V1_LESSONS_AND_BENCHMARKS.md)
