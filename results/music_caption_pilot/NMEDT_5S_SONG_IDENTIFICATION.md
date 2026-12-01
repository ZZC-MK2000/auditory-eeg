# NMED-T 五秒认歌实验

NMED-T 的 20 位听者各听 10 首歌，每次完整播放对应一个物理试次。根据歌曲触发码定位，在每次播放的第 15 秒起取 12 个连续的 5 秒窗，合计 2,400 个无重叠窗。使用项目已有的 82 电极、200 Hz 缓存，缓存的滤波在裁幅之前。歌曲描述由本地参考 MP3 生成，训练和评分目标均为歌曲身份。

每位听者留出 2 首歌的播放作验证和另外 2 首歌的播放作测试，余下 6 首用于训练。共 120 次训练、40 次验证和 40 次测试。每首歌在测试中恰好出现四次。歌曲会通过其他听者的播放出现在训练集中，同一听者和歌曲的播放只落在一个划分。

模型把同一歌曲的 EEG 窗与该歌曲的 CLAP 文本原型配成正例。原型由训练折涉及的不同音频窗的 caption 嵌入等权平均后归一化。其他九首歌的原型用于比较。测试逐窗在十个原型中取余弦最高项，整次播放对 12 窗的分数取平均后再取最高项。验证先按试次 Top‑1、再按逐窗 Top‑1 选择检查点。

## 两个随机种子的均值

| 方法 | 5 秒窗 Top‑1 | 整次播放 Top‑1 | 测试池化有效秩 |
|---|---:|---:|---:|
| 19 电极 | 3.54% | 1.25% | 15.49 |
| 全通道 CSP | 1.15% | 1.25% | 15.43 |
| 全局与真实分区 CSP，协方差惩罚 | 1.46% | 0.00% | 16.42 |
| 全局与真实分区 CSP，相关系数惩罚 | 1.98% | 1.25% | 26.28 |
| 全局与真实分区 CSP，去掉秩损失 | 0.94% | 0.00% | 9.67 |

十选一随机水平为 10%。分区 CSP 加协方差惩罚时，91.77% 的测试窗被预测为同一听者在训练时听过的六首歌之一，相关系数惩罚时为 89.06%。均匀猜测落入这六首歌的比例是 60%。这说明预测强烈偏向训练中出现过的听者与歌曲组合。这项统计使用实际预测和试次清单。

复核了所有十个检查点的逐窗预测、训练折原型，以及新旧 NMED-T 缓存中的听者与歌曲标签。分割核查确认每个完整播放只对应一个划分，所有连续窗间隔恰为 5 秒。逐种子结果在 `nmedt_5s_song_identification/summary.json` 和 `nmedt_5s_song_correlation/summary.json`。

## 复现

使用项目 Python 环境、本地数据根目录和原来的 LAION‑CLAP 快照。每次运行指定空输出目录。

```text
python code/auditory_encoder/prepare_nmedt_song_identification.py --data-root <项目数据根目录> --clap-dir <CLAP 快照> --out results/music_caption_pilot/nmedt_5s_cache
python code/auditory_encoder/train_music_caption_alignment.py --cache results/music_caption_pilot/nmedt_5s_cache --out results/music_caption_pilot/nmedt_5s_song_identification --split trial --positive-unit song --arms legacy19 global_csp regional_csp regional_no_rank_loss --rank-loss covariance --batch 96
python code/auditory_encoder/train_music_caption_alignment.py --cache results/music_caption_pilot/nmedt_5s_cache --out results/music_caption_pilot/nmedt_5s_song_correlation --split trial --positive-unit song --arms regional_csp --rank-loss correlation --batch 96
```
