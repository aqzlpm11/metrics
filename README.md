# metrics

可复用的评测指标库。当前提供同文本语音韵律比较，支持 Python、单对命令行和批量 JSONL。只需 CPU，无需预训练权重、联网推理或 GPU。

## 快速开始

推荐使用 Linux 和 Python 3.10 或 3.11。在仓库根目录执行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install .
speech-metrics list
speech-metrics prosody reference.wav candidate.wav
```

Windows PowerShell 用 `.venv\Scripts\Activate.ps1` 激活环境。pyworld 和 pysptk 在没有适用 wheel 的平台需要 C/C++ 编译工具链和 Python 开发头文件。运行时仅读取本地音频。所有算法都通过 Python 包安装，没有模型文件需要单独下载。

## 如何选择

若想忽略说话人的整体音高差，优先用 **f0_centered_rmse**。越小表示两段话的相对音高起伏越接近。想知道差异来自哪里，可以同时检查音域差和 Pearson 相关。例如把整句提高一个八度，理想情况下去均值误差仍为零，绝对误差为 12 半音。若把音高变化幅度缩小一半，Pearson 仍可接近 1，去均值误差会增大。

| JSON 字段 | 更相似 | 含义 |
|---|---|---|
| f0_centered_rmse | ↓ | 对齐后分别减均值，计算音高均方根误差，单位为半音 |
| pitch_range_diff | ↓ | 两段有声帧的 P95−P5 音域之差的绝对值，单位为半音 |
| delta_f0_w1 | ↓ | 两条有声音高序列的一阶差分分布之间的 Wasserstein-1 距离 |
| f0_dtw | ↓ | 插值后各自减去有声中位音高，按音高绝对差做 DTW，取路径平均代价 |
| f0_pearson | ↑ | 对齐后的音高 Pearson 相关，反映轮廓走势 |
| f0_ccc | ↑ | 对齐后的音高一致性相关，受均值和幅度影响 |
| joint_dtw | ↓ | 联合音高和相对能量的 DTW 路径平均代价 |
| f0_rmse | ↓ | 对齐后的绝对音高均方根误差，单位为半音 |

这些指标要求同一句文本，程序不做语音识别。DTW 可吸收时长差异，比较停顿或节奏时应另测时间指标。距离没有通用合格阈值。普通话字调会进入 F0，跨音色结果也可能受基频误检影响。

## Python

```python
from speech_metrics import METRICS, compare, compare_features, extract, aligned_f0

scores = compare("reference.wav", "candidate.wav")
print(scores["f0_centered_rmse"])
print(METRICS["f0_centered_rmse"])  # ('min', 'semitones')

# 同一参考比较多次时复用特征
ref = extract("reference.wav")
for path in ["take1.wav", "take2.wav"]:
    print(path, compare_features(ref, extract(path)))

# 已对齐的 Hz 序列，0 表示无声。返回四个对齐类指标
print(aligned_f0([100, 0, 120, 150], [200, 0, 240, 300]))
```

## 批量使用

创建 UTF-8 文件 `pairs.jsonl`，每行一个对象。相对路径以清单所在目录为基准。可选的 id 默认是从 1 开始的行号。

```jsonl
{"id":"a","reference":"ref.wav","candidate":"take1.wav"}
{"id":"b","reference":"ref.wav","candidate":"take2.wav"}
```

```bash
speech-metrics batch pairs.jsonl > scores.jsonl
```

输出保持顺序，每个非空行对应一个含 line、id 和 metrics 的对象。失败行包含 error，后续行继续处理。存在失败行时命令返回 1。单对输入直接输出指标字典。可用 `python -m speech_metrics` 替代命令名。

## 数值约定

- 支持 SoundFile 可解码的文件，推荐单声道 PCM WAV。声道取均值，重采样至 16 kHz，不自动裁剪静音。每段限制在 0.1 至 30 秒，DTW 的时间和内存开销与两段的帧数乘积成正比。
- WORLD DIO 加 StoneMask，搜索范围 65–560 Hz，帧移 10 ms。半音值为 `12 log2(F0 / 100 Hz)`。无声帧不参与音域统计。delta_f0_w1 先去掉无声帧再差分，因而会跨越无声间隔。
- 对齐类指标用 CheapTrick 频谱经 pysptk.sp2mc 提取 24 阶梅尔倒谱，alpha 为 0.42，去掉第 0 项。按欧氏距离做全局 DTW，保留路径上两侧均有声的帧对，重复匹配按路径计数。若 x、y 是对齐后的半音序列，主指标为 `sqrt(mean(((x-mean(x))-(y-mean(y)))**2))`。
- 对齐后的共同有声帧对不足两个时抛出 ValueError。平坦轮廓按实验约定在 Pearson 两个标准差中各加 1e-8，CCC 分母加 1e-10，因此常量轮廓的相关值为 0，不能据此断言轮廓不相似。
- 两个直接 DTW 指标对无声位置线性插值，边缘延用最近有声值。联合代价为 `hypot(Δ半音 / 3, ΔdB / 10)`。能量采用 30 ms RMS，各句峰值归零，最低 −48 dB。所有 DTW 使用 librosa 默认步长，先最小化总成本，再除以路径长度。

## 验证与扩展

```bash
python -m unittest discover -s tests -v
```

测试临时合成波形，覆盖移调、幅度变化、无声输入、重采样和批量错误处理。若有兼容的实验包，可用 `python examples/verify_lab.py /path/to/work` 核对 44 对的 352 个数值。该可选脚本需要外部 audio 目录和 acoustic.json，日常评测与单元测试均不依赖它们。

新增评测领域可在 `src/speech_metrics/` 下增加独立模块，分别定义 API、方向、单位、输入限制与测试。贡献约定见 [AGENTS.md](AGENTS.md)。
