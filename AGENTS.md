# PaperTranslator v2 — 工作区开发规范（AGENTS.md）

## 1. 项目定位

本项目是 **PaperTranslator v2**，定位为追求最高上限的**本机桌面科研论文翻译工作台**（兼容浏览器访问，后端架构预留云端扩展能力）。

核心能力围绕 **统一文档中间表示（Canonical Document IR）** 构建三条输入轨道：
1. **Track A · 源码级编译轨道（arXiv / LaTeX `.tex`）**：AST 级解析保护公式/宏/引用/版式，翻译文本节点后注入多语种排版包，由本机 TeX Live 重编译，追求 100% 出版级保真。
2. **Track B · PDF 深度理解与富文本重排轨道**：多信号版面与三线表解析 + 行内富文本样式保留 + HarfBuzz/多语种字体回退渲染 + 可选 VLM 疑难区兜底，全维度超越 v1。
3. **Track C · 结构化文档统一接入**：DOCX / PPTX / EPUB / Markdown / HTML / SRT 映射至同一 IR，共享翻译大脑、术语库、翻译记忆库与双栏校对工作台。

详细架构与里程碑见 `docs/V2_BLUEPRINT.md`，v1 历史踩坑与黄金基准见 `docs/V1_LESSONS_AND_BENCHMARKS.md`。开始任何核心模块开发前**必须先通读这两份文档**。

---

## 2. 本机环境与防冲突铁律（最高优先级，严禁违反）

1. **先勘测、再行动**：安装任何依赖或运行构建前，必须先盘点本机已有工具与 Conda 环境，**严禁重复安装已存在的工具**。
2. **绝不重复安装的重型基建**（本机已知已安装或待复核）：
   - **TeX Live 2026**（`C:\Users\test\texlive\2026\bin\windows`）：直接复用其 `xelatex` / `lualatex` / `latexmk`，编译仅在独立临时目录执行，绝不修改系统 TeX 配置。
   - **Node.js 22**（`C:\Users\test\node22`）：前端直接使用此 Node，所有包锁定在项目 `frontend/node_modules`，**严禁执行 `npm install -g` 或 `pnpm add -g` 污染全局**。
   - **Pandoc / Git / GitHub CLI (`gh`) / Conda**：直接复用系统已有版本。
3. **Python 严格环境隔离**：
   - **严禁**向 Conda `base`、用户已有其他 Conda 环境、系统 Python 或 MSYS2 Python 安装任何包。
   - 必须为本项目创建独立命名的 Conda 环境（建议名称：`paper-workbench`，Python 3.11），项目内所有 Python / pytest / uvicorn 命令**必须显式指向该专属环境的解释器**。
   - ⚠️ **特别注意**：本机 `PATH` 中 `C:\msys64\mingw64\bin\python.exe` 排位靠前，绝不可误用 MSYS2 Python 运行项目或安装包。
4. **桌面壳不强制引入重工具链**：
   - 仅当本机**已存在** Rust / Cargo 时才考虑 Tauri 桌面壳；若未安装 Rust，使用系统自带 WebView2（`pywebview` 轻量封装）+ 浏览器双入口，**严禁为了桌面壳强行安装 Rustup / Visual Studio Build Tools**。
5. **复用旧工作区重型只读资产，严禁改动旧仓库**：
   - 旧仓库位于 `C:\Users\test\Desktop\create\Translation`，**仅作只读参考与评测对照基准，严禁修改或删除旧仓库任何文件**。
   - 可从旧仓库按需只读引用或复制本地已有模型（`app/data/models/doclayout_yolo_docstructbench_imgsz1024.onnx`）、思源字体（`app/fonts/`）、基础术语表（`app/glossary/cs_terms.csv`）及真实基准论文（`documents/originals/`），避免重复下载。

---

## 3. 工程质量与核心架构红线

- **评测驱动（Eval-Driven）**：每一个解析/排版/翻译内核里程碑都必须通过自动化回归测试 + 真实论文黄金基准评测（BIoU、UTB、样式保真率、链接/目录完整率、术语一致性、视觉渲染检查），不能只依赖纯中文 Mock。
- **零老坑复发**：`docs/V1_LESSONS_AND_BENCHMARKS.md` 中记录的每一类 v1 真实缺陷，都必须在 v2 对应模块中有自动化单元测试守卫。
- **跨平台编码与安全**：
  - 所有 CLI / 终端输出必须兼容 Windows 默认 GBK 控制台（禁止裸打印未保护的 `✔`/`✘`/`✓` 等非 GBK 字符）；
  - 本机 HTTP/WebSocket 服务仅绑定 `127.0.0.1`，必须强制校验 `Host`（含端口、大小写不敏感）、`Origin` 与自定义鉴权头/令牌，文件打开与写入接口严格限制白名单；
  - 所有持久化文件（数据库、配置、输出 PDF/文档）采用原子写入或事务提交，中途取消/异常绝不留损坏半截文件。
- **隐私与数据目录**：API Key、SQLite 数据库、缓存、用户文档、大模型权重一律放在 `.gitignore` 忽略的 `data/` 与 `benchmarks/private/` 下，严禁提交到版本库。
