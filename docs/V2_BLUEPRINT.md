# PaperTranslator v2 — 最高上限总体架构与实施蓝图

> 目标：打造面向科研工作者的下一代**双轨高精度文档翻译与交互式校对桌面工作台**。
> 核心策略：**LaTeX 源码级出版编译（Track A）+ PDF 深度 Document IR 与富文本排印（Track B）+ 统一多格式（Track C）+ 学术级多阶段翻译大脑 + 双栏同步精修工作台**。

---

## 一、总体架构全景

```mermaid
flowchart TB
    subgraph UI["交互式桌面科研工作台（React + TS + PDF.js / WebView2 桌面壳）"]
        U1["双栏同步预览（原文 ↔ 译文 / SyncTeX 定位）"]
        U2["点击段落精修 / 换模型重译 / 局部回写"]
        U3["可视化术语库 & 翻译记忆管理"]
        U4["持久化任务队列 / 实时进度 / 质量与费用看板"]
    end

    subgraph API["本地服务层（FastAPI + AsyncIO + SSE/WS · 127.0.0.1 安全隔离）"]
        A1["任务调度器 & 断点续传引擎"]
        A2["安全中间件（Host/Origin/启动随机 Token/路径白名单）"]
    end

    subgraph TRACKS["三轨解析与写回引擎"]
        TA["Track A · arXiv / LaTeX 源码轨道\nAST 解析 → 文本节点抽取 → xeCJK/ctex 注入 → TeX Live 2026 重编译"]
        TB["Track B · PDF 深度 IR 轨道\nAI 版面+三线表识别 + 原生富文本提取 + VLM 疑难兜底 → HarfBuzz 排印回填"]
        TC["Track C · 统一多格式轨道\nDOCX / PPTX / EPUB / Markdown / HTML / SRT"]
    end

    subgraph IR["Canonical Document IR（统一树形语义 + 版面锚点）"]
        I1["Document → Section / Page → Block / TableGrid → InlineSpan (样式/公式/引用/链接)"]
    end

    subgraph BRAIN["学术级翻译大脑（4 阶段闭环）"]
        B1["① 文档画像 & 章节树大纲"]
        B2["② 全文术语表 & 符号表（可先审后译）"]
        B3["③ 章节路径 + 邻段滑窗 + 内联语义标签翻译"]
        B4["④ 规则快检 + 可选 LLM Critic 二遍润色"]
    end

    subgraph STORE["SQLite 持久化存储（WAL 模式）"]
        S1["翻译记忆库 TM（精确哈希 + FTS5 模糊匹配）"]
        S2["多语种/多领域术语库 & 人工校对锁定"]
        S3["任务队列 / 检查点 / Token 与费用台账"]
    end

    UI <--> API
    API --> TRACKS
    TA <--> IR
    TB <--> IR
    TC <--> IR
    IR <--> BRAIN
    BRAIN <--> STORE
    API <--> STORE
```

---

## 二、仓库目录结构规划

```text
PaperTranslator-v2/
├─ AGENTS.md                           # 本工作区开发规范与环境防冲突铁律
├─ docs/
│  ├─ V2_BLUEPRINT.md                  # 本文档：架构与里程碑
│  └─ V1_LESSONS_AND_BENCHMARKS.md     # v1 实战避坑录与基准资产
├─ backend/
│  ├─ pyproject.toml                   # 依赖声明（安装进独立 conda 环境）
│  ├─ app/
│  │  ├─ main.py                       # FastAPI 入口、安全中间件、生命周期
│  │  ├─ config.py                     # 分层配置（显式 > DB/JSON > 环境变量补缺）
│  │  ├─ ir/                           # Canonical Document IR 数据契约与序列化
│  │  ├─ db/                           # SQLite schema、TM、术语库、任务与费用台账
│  │  ├─ brain/                        # 4 阶段翻译大脑、多厂商异步客户端、质检与 Critic
│  │  ├─ tracks/
│  │  │  ├─ latex/                     # Track A：arXiv 拉取、LaTeX AST、编译与自动修复
│  │  │  ├─ pdf/                       # Track B：版面/三线表、富文本提取、HarfBuzz 排版、回填、VLM
│  │  │  └─ formats/                   # Track C：DOCX / PPTX / EPUB / MD / HTML / SRT
│  │  ├─ services/                     # 任务队列调度、局部精修重渲染、工作流编排
│  │  └─ api/                          # REST + SSE/WS 路由
│  └─ tests/                           # 单元测试 + 集成测试 + 契约测试
├─ frontend/                           # React + TypeScript + Vite + PDF.js 工作台
│  ├─ package.json                     # 局部依赖，绝不全局安装
│  └─ src/
├─ desktop/                            # 桌面启动壳（WebView2/pywebview 或已有 Rust 时的 Tauri）
├─ eval/                               # 黄金评测引擎（BIoU/UTB/样式保真/链接/术语一致性/视觉 Diff）
├─ scripts/                            # 环境勘测、一键启动脚本（显式绑定专属 conda python）
├─ benchmarks/                         # 评测集配置与私密论文目录（私密 PDF 由 .gitignore 忽略）
└─ data/                               # 本地数据库、缓存、模型引用（.gitignore 忽略）
```

---

## 三、核心技术方案详解

### 1. Canonical Document IR（统一文档中间表示）
不再用扁平的 `Block(text: str)`，而是**结构与样式无损的语义树**：
- **`DocumentIR`**：元数据（源/目标语、学科画像、轨道类型、源文件指纹）、章节树 `sections`、页列表 `pages`、逻辑块表 `blocks`（支持跨页/跨栏单块多锚点）。
- **`BlockNode`**：类型枚举（`title`, `heading`, `paragraph`, `list_item`, `table`, `caption`, `equation_display`, `footnote`, `reference`, `code`, `header_footer`）、逻辑归属章节 `section_id`、是否可译及原因、原位置锚点 `anchors: list[SourceAnchor]`（一个跨栏段可拥有多个页面几何框或 LaTeX 源码行列范围）。
- **`TableGrid`**：显式行列网格、合并单元格 `(row_span, col_span)`、表头标记、各单元格内嵌 `BlockNode`。
- **`InlineSpan`**：文本节点 + 富文本样式（`bold`, `italic`, `monospace`, `superscript`, `subscript`, `color`, `font_size`）+ 不可译原子节点（`InlineMath`, `CiteAnchor`, `LinkSpan`, `FootnoteRef`, `LatexCommand`）。
- **与大模型交互的轻量标记协议**：将 `InlineSpan` 序列序列化为紧凑且防篡改的内联 XML/短标签（例如 `We evaluate <i id="1">productive failure</i> <cite id="2">[12]</cite> with <m id="3"/>.`），模型只需保序保留标签 ID；译后经严格解析校验重建富文本 `InlineSpan`，既保留粗斜体和超链接，又无需译后再靠正则去猜 `[12]` 在哪。

### 2. Track A · arXiv / LaTeX 源码级编译引擎（出版级天花板）
1. **输入支持**：直接输入 arXiv ID / URL（自动拉取 e-print 源码包）、本地 `.tar.gz`/`.zip` 或本地 `.tex` 文件夹。
2. **多文件工程解析**：自动识别主 `.tex` 文件，递归展开 `\input` / `\include` / `.bbl`，保留原始文件树，绝不破坏 BibTeX 参考文献结构。
3. **AST 级精准保护与抽取**：
   - 保护全部数学环境（`$...$`, `$$...$$`, `\[...\]`, `equation`, `align`, `gather`, `eqnarray` 等）、宏定义（`\newcommand`）、引用标签（`\label`/`\ref`/`\cite`/`\eqref`）、代码环境（`verbatim`/`lstlisting`/`minted`）、绘图（`tikzpicture`）、注释与导言区。
   - 精准抽取标题、摘要、章节名、正文段落、列表项、表格单元格文本、图注/表注、脚注，并保留内联命令（`\textbf`, `\emph`, `\texttt`, `\href`, `\footnote`）的语义标记。
4. **多语种编译注入（复用本机 TeX Live 2026）**：
   - 自动检测引擎需求并注入对应宏包（译中文注入 `ctex` / `xeCJK` + Windows 系统/思源字体；译日文注入 `luatexja` / `xeCJK`；译韩文配置韩文字体；译俄/欧配置 `fontspec` + `polyglossia`）。
   - 严格清洗译文中的裸 LaTeX 特殊字符（`%`, `#`, `&`, `_`, `$`）避免编译报错。
5. **自动编译与错误自愈闭环**：
   - 在独立临时沙箱目录运行 `latexmk -xelatex -interaction=nonstopmode`（失败可自动尝试 `lualatex`）；
   - 解析 `.log` 定位出错行号 → 精确定位对应 `BlockNode` → 触发“LaTeX 语法修复重试”或回退单段原文重编，保证**绝不因为某一段翻译语法瑕疵导致整篇 PDF 编译失败**。
6. **输出形态**：纯译文 PDF、**双语源码编译版**（每段原文下方嵌入柔和样式译文，自动重分页、零溢出）、以及 **SyncTeX 双向定位映射**（前端点击任意译文段直达原文位置）。

### 3. Track B · 无源码 PDF 深度理解与专业排印引擎
1. **多信号版面与三线表解析**：
   - AI 版面模型（默认复用本地 DocLayout-YOLO，并支持切换/接入 Apache-2.0 的 PP-DocLayout / 表格结构识别模型）识别页眉/页脚/图/表/独立公式/标题/题注/正文与阅读顺序；
   - **三线表专项解析**：无竖线表通过表格结构模型 + 列投影聚类重构 `TableGrid`，逐单元格精准翻译与框内排版；
   - **原生富文本抽取**：从 PyMuPDF `dict`/`rawdict` 字符与 span 级提取字体样式、粗体/斜体/等宽、颜色、上下标与链接，映射到 `InlineSpan`（不再压成单一样式纯文本）；
   - **原生旋转页支持**：按页面旋转矩阵在显示坐标系解析并在逆变换坐标系回写，不再整份退回白底覆盖；
   - **扫描页增强**：RapidOCR（保留 v1 调优参数）+ 可选背景色采样/修复（解决深色纸背白条）+ 可选 **VLM 区块增强**（对极复杂表格、扫描公式、图表内文字按需裁图调用视觉模型）。
2. **多语种富文本排印内核**：
   - 引入 **HarfBuzz（`uharfbuzz`）+ `fontTools`** 构建统一字体度量与 Fallback 链：逐字/逐段匹配最佳字体（中文宋体/黑体、日文、韩文、西里尔、拉丁、数学符号），测宽与绘制 100% 同源，彻底根治韩语缺字、西文宽度漂移与混合排版错位。
   - 完整实现行内富文本混排（同段内共存斜体/粗体/代码/上标/公式）、行首行尾禁则（严守 `len(line) > 1` 防死循环）、逐行避障、两端对齐、同级标题众数字号对齐、以及**基于内联 `<cite>`/`<link>` 锚点的精准超链接重建**。
3. **多形态输出**：原版保真替换 PDF、前后页/左右/上下对照 PDF（两遍法 100% 保目录与跨页链接）、以及**流式重排双语阅读版（HTML / 自动分页双语 PDF）**。

### 4. 学术级翻译大脑与 SQLite 持久化层
- **异步高并发引擎**：`asyncio` + `httpx.AsyncClient`（原生支持即时取消、连接池关闭、429 `Retry-After`、端点级参数能力探测缓存如 `supports_thinking`）。
- **4 阶段工作流**：
  1. 文档画像（学科/体裁/语言检测/章节大纲）；
  2. 全文术语表与缩写抽取（支持方向过滤，绝不把中文术语注入外语目标）→ 桌面端支持“先审核术语表再开译”；
  3. 章节树 + 前后邻段滑窗上下文 + 内联标签批量翻译；
  4. 分层质检（多语种长度带、数字/标签/占位符校验、精准元话语检测、重复检测）+ 可选 **LLM Critic 二遍精翻**（针对核心章节或高价值论文）。
- **SQLite 数据库（`data/workbench.db`，WAL 模式）**：
  - 翻译记忆库（精确键 + FTS5 模糊检索，支持跨文档复用与增量翻译）；
  - 人工编辑覆盖表（用户在工作台改过的段落被锁定，局部重渲染或整篇重新导出时永久保留）；
  - 持久化任务队列、分步检查点、以及精确的 Token/费用统计。

### 5. 交互式本机桌面科研工作台
- **核心界面（React + TypeScript + Vite + PDF.js）**：
  - **项目与任务队列侧栏**：多文档排队、暂停/恢复/取消、支持拖入 PDF / `.tex` / DOCX / PPTX / MD / SRT 或直接粘贴 arXiv ID；
  - **双栏同步精读与精修画布**：左原文 PDF、右译文 PDF（或流式双语视图）同步滚动与段落高亮联动；点击任意段落可查看原文、命中的术语、质量标记，直接手动修改译文或一键“换模型/加指令重译”，并触发**单页/单段快速局部回写 PDF**；
  - **术语与记忆抽屉**：可视化增删改术语、按文档/领域切换、导入导出 CSV；
  - **评测与成本面板**：实时显示 Token 消耗、预估/实际费用、BIoU/UTB 质量提示与失败段一键补齐。
- **桌面封装**：本地优先检测是否已有 Rust；若无 Rust，则由轻量 Python WebView2 窗口（`pywebview`）直接承载前端构建产物（同时保留 `--browser` 浏览器模式），零额外重工具链安装。

---

## 四、Step 0 环境勘测与隔离清单（新对话第一件事）

新工作区开启后，在安装任何包之前必须先执行只读勘测：
1. 枚举本机 Conda 安装路径及现有环境列表（`conda info --envs`），确认不与现有环境重名；
2. 检查已存在的工具及版本：`xelatex` / `lualatex` / `latexmk`（TeX Live 2026）、`node` / `npm`（Node 22）、`pandoc`、`git`、`gh`、`nvidia-smi`（确认是否具备 CUDA 加速）、`rustc`/`cargo`（仅检测，缺失不装）；
3. 创建独立 Conda 环境：`conda create -n paper-workbench python=3.11 -y`；
4. 明确记录 `paper-workbench` 环境的 `python.exe` 绝对路径，写入 `scripts/` 启动器，彻底避开 MSYS2 Python（`C:\msys64\mingw64\bin\python.exe`）；
5. 检查旧仓库本地大文件（`doclayout_yolo...onnx`、思源字体、基准论文），规划只读引用或单次本地拷贝策略。

---

## 五、分阶段里程碑与硬验收门禁

每个阶段都必须**端到端可运行、有自动化测试、有真实论文验收**，杜绝“造了半年空壳跑不出成品”：

| 里程碑 | 核心交付 | 硬验收门禁 |
|---|---|---|
| **M0 · 底座与基准** | 环境勘测、独立 Conda 环境、仓库骨架、`Canonical Document IR` 数据契约、`eval/` 黄金评测脚本 | `pytest` 跑通 IR 契约测试；旧仓库两篇真实论文可作为基准输入计算基线指标 |
| **M1 · 翻译大脑与存储** | SQLite（TM / 术语库 / 任务队列 / 费用账本）、异步多服务客户端、4 阶段翻译管线（含内联标签、滑窗上下文、质检、可选 Critic） | 覆盖全部 v1 翻译类回归用例 + 修复 v1 的 `zh→ja`、非中文术语污染、400 探测缓存、空配置覆盖 env |
| **M2 · Track A（arXiv/LaTeX 轨道）** | arXiv 下载 + LaTeX AST 解析 + 多语种编译注入 + TeX Live 2026 沙箱编译 + 语法错单段自愈 + 双语编译版 + SyncTeX 映射 | 在 3 篇真实 arXiv 顶会源码论文上端到端编译出高质量中文 PDF（公式/三线表/引用/目录 100% 原生保真，0 编译崩溃） |
| **M3 · Track B（深度 PDF）+ Track C** | AI 版面+三线表网格识别、原生富文本提取、HarfBuzz 多语种排印（通吃中英日韩俄欧）、旋转页原生支持、目录与链接重建、DOCX/PPTX/MD/EPUB/SRT | 在两篇旧基准论文 + 三线表/韩语/中文/扫描/旋转论文上全面跑赢 v1 的 BIoU/UTB/样式/链接/目录指标 |
| **M4 · 桌面科研工作台** | FastAPI + SSE 安全后端、React+TS+PDF.js 双栏同步视图、点击段落人工精修/重译并局部回写 PDF、可视化术语库、批量队列、桌面原生窗口启动器 | 真机端到端走通：导入 arXiv 或 PDF → 审核术语 → 翻译 → 双栏对照 → 修改某段并局部回写 → 导出成品；安全测试全绿 |
| **M5 · 极限打磨** | VLM 疑难表格/扫描公式/图内文字增强通道、流式双语阅读导出、100+ 页大文档性能与内存压测、一键诊断与分发脚本 | 100+ 页论文稳定运行无内存泄漏，全套黄金基准与回归测试全绿 |
