# 停一拍 · 离线版

可以直接打开 [已生成的 HTML](../docs/index.html)，也可以从 [Releases 下载单文件](https://github.com/Yufei-Z/yipai-voice/releases/download/compare-v1.0/pause.html)。不需要模型、麦克风或服务器。

- `lines.json` 包含 22 句虚构台词与两种预设音色。
- `tts.py` 使用本机 [Qwen3-TTS CustomVoice](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit) 生成示范，不接受录音参考或声纹。
- `lessons.json` 定义七次练习、19 条音轨、字幕、自检问题和延伸阅读。音轨里的整数表示两个片段间插入的静音毫秒数。第一课的两处间隔分别为 900 和 140 毫秒，交换位置，共用同一组语音采样。
- `build.py` 对单声道 PCM 采样做限幅、淡入淡出和拼接，将 16 kHz WAV、字幕与波形内嵌到 `template.html`。生成的内容安全策略只允许匹配摘要的脚本与内嵌音频，禁止页面主动连接网络。
- 离线版「表达习惯」只在 `file:` 页面提供本地文件选择。按每条记录的 `audio` 字段去重，读取首份非空 `transcript`。同时选中几天的日志即可汇总。文件正文不进入浏览器持久存储，不会发给模型。若使用外部资料链接，浏览器会打开相应网站。

## 从头生成

在项目根目录执行下列命令。先按主 README 准备两个环境。若只想听练习，直接打开已有 HTML 即可，跳过约 3.08 GB 的 TTS 模型下载。

```bash
uv pip install --python .venv/bin/python -r requirements-benchmarks.txt
.venv/bin/python download_models.py tts
takes=$(mktemp -d)
.venv-mlx/bin/python practice/tts.py "$takes"
.venv/bin/python practice/build.py "$takes" --out "$takes/pause.html"
open "$takes/pause.html"
```

固定的采样种子方便重复制作。不同运行库、芯片与模型版本仍然可能带来音色和停顿差别。可用 `--only p2a --take 1` 重新生成某一句，试听检查后再用 `build.py` 重建。

发布前只从新建的合成目录取样，并听完所有轨道。HTML 包含完整音频字节，不要混入私人录音，也不要发布本机的听写日志或基于本人原声的练习页。运行 `.venv/bin/python -m unittest test_practice` 可检查公开页的内嵌音频是否与已复核的版本相同。测试按播放顺序对 19 个完整 WAV 文件拼接后的内容取 SHA-256。重新合成可能让校验失败，确认音频来源后再更新测试。
