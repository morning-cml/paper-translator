"""运行路径解析：源码运行与打包运行（PyInstaller）共用一套规则。

打包后目录结构变了，必须区分两类路径，否则程序一冻结就找不到文件：

* **资源目录**（只读，随程序分发）：web 前端、默认术语库、皮肤
  - 源码运行 → `app/`
  - 打包运行 → PyInstaller 的临时解包目录 `sys._MEIPASS`（每次启动重建）

* **用户数据目录**（可写，跨版本保留）：config.json（含 API Key）、翻译缓存、
  版面模型、用户字体
  - 源码运行和工作区内的 Windows 单文件版 → `app/data/`
  - 其他打包运行 → exe 同级的 `data/`（便携优先）；若该处不可写（如装在
    Program Files、或 macOS 的 .app 包内），退回各平台用户目录下的
    `论文翻译工具/`（Win=%APPDATA%、mac=~/Library/Application Support、
    Linux=~/.local/share）

**关键**：用户数据绝不能放进 `_MEIPASS`——那是临时目录，程序一退出就被删，
API Key 和翻译缓存会凭空消失。
"""
from __future__ import annotations

import contextlib
import os
import sys
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

# 数据目录名。**故意不从 version.py 导入**：那个是随时可改的「产品名」，
# 这个是老用户硬盘上已经存在的目录名——两者绑死的话，将来再改一次名就会
# 又一次悄悄丢掉所有人的 Key 和缓存。改这里必须同时加一条迁移（见下）。
APP_NAME = "论文翻译工具"
WINDOWS_PRODUCT_DIR = Path("dist", "windows")
_LEGACY_APP_NAMES = ("PDF翻译工具",)   # v1.1.0 及更早
_SOURCE_USER_ITEMS = {"config.json", "cache", "models", "error.log", "selftest_out"}


def is_frozen() -> bool:
    return getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")


def resource_dir() -> Path:
    """只读资源根目录。"""
    if is_frozen():
        return Path(sys._MEIPASS)          # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def workspace_root() -> Path | None:
    """源码和放在成品目录里的单文件版共用同一个工作区。"""
    if not is_frozen():
        return resource_dir().parent
    executable_dir = Path(sys.executable).resolve().parent
    root = executable_dir.parent.parent
    if sys.platform == "win32" and executable_dir == root / WINDOWS_PRODUCT_DIR:
        if ((root / "app" / "config.example.json").is_file()
                and (root / "documents" / "README.md").is_file()):
            return root
    return None


def _writable(p: Path) -> bool:
    try:
        p.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=p, prefix=".write-test-"):
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def _adopt_legacy_dir(base: Path) -> Path:
    """程序改名后的一次性目录迁移（PDF翻译工具 → 论文翻译工具，2026-07-30）。

    老用户的 `config.json`（含 API Key）和 `cache/translations.json` 都躺在旧名
    目录里。不搬 = Key 要重填、**翻译缓存全部作废**——而缓存是真花过钱的，
    README 承诺的"同文档重跑几乎零成本"就是靠它。

    同盘 rename 是原子操作、不复制字节，几百 MB 的缓存也是瞬间完成。
    失败（无权限 / 目录被占用 / 跨卷）就**继续用旧目录**：名字不一致只是难看，
    丢数据是事故。
    """
    new = base / APP_NAME
    if new.exists():
        return new
    for legacy in _LEGACY_APP_NAMES:
        old = base / legacy
        if not old.is_dir():
            continue
        try:
            old.rename(new)
        except OSError:
            return new if new.is_dir() else old
        return new
    return new


def _app_data_dir() -> Path:
    """便携目录不可写时的回退：各平台的用户级应用数据目录。"""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA")
                    or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:  # Linux / 其他
        base = Path(os.environ.get("XDG_DATA_HOME")
                    or Path.home() / ".local" / "share")
    return _adopt_legacy_dir(base)


_user_dir_cache: Path | None = None


def _workspace_app_dir() -> Path | None:
    if not is_frozen():
        return resource_dir()
    workspace = workspace_root()
    return workspace / "app" if workspace is not None else None


def user_dir() -> Path:
    """可写的用户数据根目录（结果缓存，避免重复探测写权限）。"""
    global _user_dir_cache
    if _user_dir_cache is not None:
        return _user_dir_cache

    app_dir = _workspace_app_dir()
    if app_dir is not None:
        shared = app_dir / "data"
        if not is_frozen() or _writable(shared):
            _user_dir_cache = shared
            return shared

    portable = Path(sys.executable).resolve().parent / "data"
    if _writable(portable):
        _user_dir_cache = portable
    else:
        fallback = _app_data_dir()
        fallback.mkdir(parents=True, exist_ok=True)
        _user_dir_cache = fallback
    return _user_dir_cache


def resource(*parts: str) -> Path:
    return resource_dir().joinpath(*parts)


def user_path(*parts: str) -> Path:
    base = user_dir()
    current = base.joinpath(*parts)
    if not parts or parts[0] not in _SOURCE_USER_ITEMS or current.exists():
        return current

    # Git 更新源码时不会自动移动已经忽略的本地数据。
    app_dir = _workspace_app_dir()
    if app_dir is not None and base == app_dir / "data":
        old_app = app_dir.parent / "程序"
        for folder in (app_dir, old_app / "data", old_app):
            legacy = folder.joinpath(*parts)
            if legacy.exists():
                return legacy
    return current


def data_file(*parts: str) -> Path:
    """优先用用户目录下的副本（用户可自行编辑，如术语库），
    没有则回退到随程序分发的只读资源。"""
    p = user_path(*parts)
    if p.exists():
        return p
    return resource(*parts)


def build_info() -> dict:
    """读取打包时写入的版本信息；源码运行时返回开发态标记。"""
    import json
    f = resource("build_info.json")
    if f.is_file():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"version": "dev", "commit": "", "built_at": "", "profile": "source"}


# ---------------------------------------------------------------------------
# 原子写出 + 临时残留清理（避免中途失败留下半截损坏产物 / 垃圾文件）
# ---------------------------------------------------------------------------

def _silent_unlink(p) -> None:
    with contextlib.suppress(OSError):
        Path(p).unlink()


def free_output_sibling(path: Path, reserved: Optional[set[Path]] = None) -> Path:
    """在 path 同目录找一个不冲突的名字：X (1).pdf、X (2).pdf …"""
    for i in count(1):
        cand = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if (not cand.exists() and not cand.is_symlink()
                and (not reserved or cand.resolve() not in reserved)):
            return cand


@contextlib.contextmanager
def staged_file(destination: Path):
    """在目标目录创建独占的临时文件，退出时清理未落位的文件。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=".paper-translator-",
                            suffix=".part", delete=False) as part:
        tmp = Path(part.name)
    try:
        yield tmp
    finally:
        _silent_unlink(tmp)


def write_atomic_text(destination: Path, content: str) -> None:
    """原子替换指定文本文件。配置与缓存必须落在调用方指定的路径。"""
    with staged_file(destination) as tmp:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, destination)


class OutputError(RuntimeError):
    """最终产物无法写出（通常是目标文件被占用）。"""


class AtomicOutput:
    """atomic_output() 的句柄，记录独立的临时文件与实际落位路径。"""

    __slots__ = ("tmp", "path")

    def __init__(self, final: Path, tmp: Path):
        self.tmp = str(tmp)
        self.path = str(final)


@contextlib.contextmanager
def atomic_output(final_path: str):
    """产物原子写出：先写同目录 .part，成功退出后再 os.replace 到最终名。

    - 翻译/生成中途抛异常或被取消 → 删掉 .part，**绝不在最终路径留下损坏文件**
      （否则用户看到的是一个打不开的半截 PDF，还以为"生成失败/被缓存搞坏了"）。
    - 最终文件被占用（正被 PDF 阅读器打开、Windows 拒绝覆盖）→ 自动换一个
      "X (1).pdf"的名字保住成果，并通过 .path 告知实际路径；实在写不出才报错。

    用法：
        with atomic_output(out) as h:
            backend.build_output(..., h.tmp, ...)
        actual_path = h.path
    """
    final = Path(final_path)
    with staged_file(final) as tmp:
        h = AtomicOutput(final, tmp)
        yield h
        try:
            os.replace(tmp, final)
        except OSError:
            alt = free_output_sibling(final)
            try:
                os.replace(tmp, alt)
            except OSError as exc:
                raise OutputError(
                    f"无法写出结果文件：“{final.name}”可能正被其他程序"
                    "（如 PDF 阅读器）打开。请关闭后重试。") from exc
            h.path = str(alt)


def sweep_temp(*paths: str) -> None:
    """清理旧版在配置和缓存旁使用固定名字的临时文件。"""
    for base in paths:
        for suffix in (".tmp", ".part"):
            _silent_unlink(str(base) + suffix)
