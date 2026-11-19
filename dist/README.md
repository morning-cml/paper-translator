# 软件成品

在本机打开 `windows/论文翻译工具.exe` 即可使用。完整版内置扫描件 OCR，需要云端翻译时可沿用自己的服务配置。

- `windows/论文翻译工具.exe` 是独立可执行文件。放到其他文件夹后，可以直接运行并使用同级的 `data/`。
- `windows/docs/` 存放使用说明、许可证和构建信息。校验值在 `windows/SHA256SUMS.txt`。
- 在本项目中运行时，配置、缓存和本地模型共用 `app/data/`。`documents/originals/` 下的文件默认输出到 `documents/translations/`。

在 `app/` 运行 `python build.py --onefile` 可生成完整版。已有成品时，通过 `--overwrite` 更新。生成物由 Git 忽略。
