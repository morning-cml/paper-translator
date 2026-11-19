"""启动备用的经典界面。

出错时会把详情写入用户数据目录中的 error.log。
"""
import os
import sys
import traceback

from src.paths import user_path, write_atomic_text

# 确保以项目根目录为工作目录（双击 .bat 已 cd，此处双保险）
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def main():
    try:
        from src.gui import main as gui_main
        gui_main()
    except Exception:
        err = traceback.format_exc()
        log = user_path("error.log")
        try:
            write_atomic_text(log, err)
            detail = f"程序启动出错，详情已写入 {log}。"
        except Exception:
            detail = "程序启动出错，无法保存日志。"
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "启动失败",
                f"{detail}\n\n{err[-1500:]}")
        except Exception:
            print(err)
        sys.exit(1)


if __name__ == "__main__":
    main()
