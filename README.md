# PaperTranslator v2

面向中国科研工作者的**本机桌面高精度论文翻译与双栏交互精修工作台**。

围绕统一的 **Canonical Document IR（规范文档中间表示）**，同时打通 **arXiv / LaTeX 源码级重编译**、**无源码 PDF 深度理解与 HarfBuzz 富文本排印**、以及 **DOCX / PPTX / EPUB / Markdown / HTML / SRT 多格式统一接入**三条轨道，共享学术级四阶段翻译大脑、SQLite 翻译记忆库、术语库与双栏同步校对工作台。

---

## 核心特性

### 1. 三轨解析与高保真输出
- **Track A · arXiv / LaTeX 源码级出版编译（`backend/app/tracks/latex/`）**
  - 直接输入 arXiv ID/链接、源码压缩包（`.tar.gz`/`.zip`）或本地 `.tex` 工程。
  - AST 级精准保护公式、自定义宏、引用标签、代码块与导言区；自动注入 `xeCJK` / `ctex` / `fontspec` 多语种排版包，调用本机 **TeX Live 2026** 在独立沙箱中重编译。
  - 支持编译日志行号回溯与**单段错误自愈**、**纯中文编译版 + 双语源码编译版**输出，以及 **SyncTeX 原文 ↔ 译文双向定位**。
- **Track B · 无源码 PDF 深度理解与专业排印（`backend/app/tracks/pdf/`）**
  - 融合 `DocLayout-YOLO` ONNX 版面模型、向量横线/列投影**三线表（booktabs）网格重构**、原生粗斜体/上下标/颜色/超链接提取、原生 0°/90°/180°/270° 旋转页支持与调优版 RapidOCR 扫描页识别。
  - 基于 **HarfBuzz（`uharfbuzz`）+ `fontTools`** 的静态多语种字体回退引擎，测宽与绘制 100% 同源，覆盖中/日/韩/英/俄/数学符号，零豆腐块缺字、零公式幽灵文字层污染。
  - **可选 VLM 疑难区增强通道（默认关闭）**：针对极复杂表格、扫描公式与图内文字高清裁图调用视觉大模型，失败自动无损回退。
  - **多形态输出**：原版保真替换 PDF、两遍法双语对照 PDF（左右/前后/上下，100% 保留目录书签与跨页超链接）、**流式自动分页双语阅读 PDF**、以及可切换阅读模式的**打印友好双语 HTML**。
- **Track C · 常用科研与办公多格式统一接入（`backend/app/tracks/formats/`）**
  - 支持 DOCX、PPTX、EPUB、Markdown、HTML、SRT 无损映射至同一 IR，保留图片、分页符、表格、嵌套代码块、链接与换行符风格，支持纯译文与双语输出。

### 2. 学术级四阶段翻译大脑与 SQLite 持久化（`backend/app/brain/`, `backend/app/db/`）
- **四阶段闭环**：① 文档画像与章节树大纲 → ② 全文术语与符号抽取（支持**先审核术语再开译**）→ ③ 章节路径 + 前后邻段滑窗 + 内联语义标签批量翻译 → ④ 多语种规则质检 + 可选 LLM Critic 二遍润色。
- **SQLite WAL + FTS5 存储（`data/workbench.db`）**：精确复合键 + FTS5 模糊匹配翻译记忆库（TM）、方向感知多领域术语库、人工修改锁定覆盖（`user_locked`）、持久化任务队列/断点检查点与 Token 费用台账。

### 3. 交互式桌面科研工作台（`frontend/`, `desktop/`, `backend/app/api/`）
- React + TypeScript + Vite + 本地打包 PDF.js（零外网 CDN），提供任务队列与 SSE 实时进度、原文 ↔ 译文双栏同步预览、段落点击高亮联动。
- 支持点击任意段落**手动精修并锁定**、**换模型/加指令重译**，并触发**单页亚秒级局部回写 PDF**，无需整篇重绘。
- 原生 **WebView2** 桌面窗口（`pywebview`）与系统浏览器（`--browser`）双入口，免装 Rust / VS Build Tools。

---

## 快速开始（Windows）

所有脚本默认严格绑定独立 Conda 环境 **`paper-workbench`（Python 3.11）** 与局部 **Node 22**，不污染 Conda `base`、MSYS2 Python 或全局 npm。

```powershell
# 1. 一键环境、字体、TeX Live 与安全体检
.\scripts\run_diagnose.ps1 --strict

# 2. 构建工作台前端（产物输出至 frontend/dist）
.\scripts\build_frontend.ps1

# 3. 启动桌面工作台（原生 WebView2 窗口）
.\scripts\run_workbench.ps1

# 其他启动模式：
.\scripts\run_workbench.ps1 --browser   # 在默认浏览器中打开
.\scripts\run_workbench.ps1 --headless  # 仅运行本地 API 服务
.\scripts\run_workbench.ps1 --check     # 自动化启动与安全门禁自检
```

---

## 常用脚本速查

| 脚本 | 用途 |
|---|---|
| `.\scripts\run_workbench.ps1` | 启动交互式桌面工作台（支持 `--browser` / `--headless` / `--check`） |
| `.\scripts\run_diagnose.ps1` | 一键全栈诊断（支持 `--strict` / `--json` / `--skip-live-test`，兼容 GBK 控制台） |
| `.\scripts\build_frontend.ps1` | 运行 `tsc --noEmit` 类型检查并用本地 Node 22 构建 `frontend/dist` |
| `.\scripts\run_pytest.ps1` | 运行全量自动化单元测试、集成测试与安全测试 |
| `.\scripts\run_ruff.ps1` | 对 `backend`、`desktop`、`eval`、`scripts` 执行 Ruff 代码规范检查 |
| `.\scripts\run_python.ps1` | 显式使用 `paper-workbench` 解释器运行任意 Python 脚本 |
| `.\scripts\package_local.ps1` | 生成清洁的本地分发包到 `dist/`（支持 `-Zip` / `-BuildFrontend`） |
| `.\scripts\run_python.ps1 eval\stress_100p.py` | 运行 100+ 页大文档性能、内存与句柄压测 |
| `.\scripts\run_python.ps1 scripts\probe_env.py --strict` | 检测 M0–M5 各里程碑环境就绪状态 |

---

## 模型与可选 VLM 配置

配置按分层优先级生效：**运行时显式参数 > SQLite 数据库 > `data/config.json` > 环境变量 > 默认值**（配置文件中的空字符串 `""` 绝不会覆盖已设置的环境变量）。

常用环境变量：
- **主翻译模型**：`PAPER_TRANSLATOR_PROVIDER`、`PAPER_TRANSLATOR_API_KEY`（或各厂商专用变量 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`MOONSHOT_API_KEY`、`DASHSCOPE_API_KEY`）、`PAPER_TRANSLATOR_BASE_URL`、`PAPER_TRANSLATOR_MODEL`
- **可选 VLM 视觉模型（默认关闭）**：`PAPER_TRANSLATOR_VLM_PROVIDER`、`PAPER_TRANSLATOR_VLM_API_KEY`、`PAPER_TRANSLATOR_VLM_BASE_URL`、`PAPER_TRANSLATOR_VLM_MODEL`
  - 跨厂商或跨主机切换时自动隔离凭证，绝不将主厂商的 `api_key` 泄露给其他厂商端点。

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
