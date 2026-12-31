# 中文听写评测

这里把两个问题分开测。第一，能否准确听到原话？第二，离用户希望拿到的成稿还差多少修改？

| 问题 | 固定数据 | 对照 |
| --- | --- | --- |
| 普通话朗读识别 | [Google FLEURS](https://huggingface.co/datasets/google/fleurs)，`cmn_hans_cn` 测试集，945 条 | Qwen3-ASR 1.7B 4-bit 与 Whisper large-v3-turbo Q4 |
| 口述转成稿 | [AASR-Bench](https://huggingface.co/datasets/Andrew0425/AASR-Bench)，全部 510 条中文，10 种场景 | 两种识别器各自的原稿、当前智能断句、同一份原稿加 [AgenticASR Refiner](https://huggingface.co/Andrew0425/AgenticASR-Refiner/tree/main/mlx-int4) |

FLEURS 是多语言朗读语音基准，中文朗读不能覆盖日常口述里的犹豫、撤回与重说。AASR-Bench 的全体样本有合成和真人录制两种来源，包含需要整理和应尽量保留的内容。其 `oral` 是口述脚本，`clean` 是目标成稿。详见 [FLEURS 论文](https://arxiv.org/abs/2205.12446) 和 [AgenticASR 论文第 3 节](https://arxiv.org/html/2607.28175v1)。

## 怎样读分数

- **识别字错率（CER）**。FLEURS 用测试集规范化转写作参考。逐条计算替换、删除和插入次数之和，再除以整套参考字符总数。越低越好。使用自定义的中文归一化，不能直接当作官方榜单成绩。
- **成稿编辑率**。AASR 用相同公式比较输出和目标成稿。它衡量需要多少字符编辑。正确的同义改写也可能扣分。研究原文使用 Gemma-4-31B-IT 逐项判断，本实验没有调用该裁判，不能与论文的 Rubric 分数直接比较。另报原始识别稿与 `oral` 的距离作诊断，口述脚本并非逐字人工核验的真值。
- **规范化**。两端都做 NFKC、OpenCC 繁转简和大小写折叠。主指标只保留 Unicode 字母、组合标记与数字，每个字母算一个字符。未做口述数字到阿拉伯数字的等价映射。另报保留标点和符号、只移除空白的编辑率。比如“十二”和“12”会被算作不同，这会影响两端比较。
- **速度**。本地预热后按完整录音计时，包含模型调用、进程通信和解码。排版耗时加在各条识别耗时上，再计算中位数和第 95 百分位。RTF 为总推理秒数除以总音频秒数。Refiner 从相同的原稿另行推理，加总是串行耗时估算。均不含下载、冷启动、音频预处理、等待用户说话、文字投递或界面时间，不能解释为实际松键延迟。
- **配对**。每条录音跑完所有方案，交替识别顺序，固定乱序种子 271828，不用个人热词、上文、历史或流式预览。智能断句可能直接返回，Refiner 对每条非空输入运行一次。Refiner 采用作者脚本中的系统提示、关闭思考、贪心解码、最多 512 个新 token，移除输出末尾的实体附注。整段离线模式未复现论文在线分块系统。
- **不确定性**。按整段录音重采样 5,000 次，给出配对差值的百分位区间。差值为前一方案减后一方案，负值代表前者编辑率更低。按片段计数时，better、tied、worse 表示编辑数减少、不变和增加。一个人或同一文稿可能重复出现，区间只描述这一批片段的抽样波动。

## 复现

先按项目 README 安装两个环境。下载命令会访问模型或数据发布站。默认缓存为 `~/.cache/self-harness/benchmarks`。从项目根目录执行。

```bash
uv pip install --python .venv/bin/python -r requirements-benchmarks.txt
.venv/bin/python download_models.py asr layout whisper
.venv/bin/python -m benchmarks.fetch fleurs
.venv/bin/python -m benchmarks.fetch aasr
.venv/bin/python -m benchmarks.refiner --fetch

.venv/bin/python -m benchmarks.evaluate fleurs
.venv/bin/python -m benchmarks.score fleurs

.venv/bin/python -m benchmarks.evaluate aasr
.venv-mlx/bin/python -m benchmarks.refiner
.venv/bin/python -m benchmarks.score aasr --refiner
```

仅对比基础模型时，跳过包含 refiner 的命令，改用 `.venv/bin/python -m benchmarks.score aasr`。评测可用 `--limit 5 --out /tmp/quick-test.jsonl` 做小样本冒烟测试。正式评分会拒绝缺项、重复或代码摘要不符的结果。完整回放支持中断后用原命令继续。若修改了推理代码，请统一指定新的 `--cache` 目录。运行中可用 `--pause-file` 指定一个文件路径，创建此文件会在两次推理之间暂停，移除后继续。

默认缓存中有公共语料、逐条预测和用时。评分命令的 `--out` 仅导出汇总 JSON。三种识别和整理模型固定版本见 [下载脚本](../download_models.py) 和 [Refiner 适配器](refiner.py)。数据版本、下载校验和与筛选规则见 [fetch.py](fetch.py)。FLEURS 数据由 Google 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。仓库只包含脚本和汇总指标，请按各数据集与模型的使用条款从上游获取。
