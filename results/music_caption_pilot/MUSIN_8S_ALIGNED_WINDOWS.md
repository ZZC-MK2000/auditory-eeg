# MUSIN-G 八秒同试次音频窗定位

> 此实验已归档。复现命令对应[实验时的代码版本](https://github.com/ZZC-MK2000/auditory-eeg/tree/840eff8e1afd616de5536c3d13507cafde428db2)。

给定一次未参与训练的播放及其音轨，从同一首歌的 12–16 个候选窗中找回 EEG 对应的准确起点。MoE 窗定位专家的 Top‑1 为 7.39%，均匀随机为 6.93%，直接预测时间位置的同结构对照为 7.31%。三者表现接近。

## 数据与划分

复用项目的 MUSIN-G 对齐核验。120 次播放均核对了连续记录中的刺激起点与 129 通道逐值一致的导出片段，事件为 `stm+`。使用实际刺激目录 `Code/ESongs` 中的 WAV。自起点 0 秒开始切 8 秒无重叠窗，尾部不足 8 秒的部分舍弃。原 EEG 先滤波后裁幅，对完整记录离线预处理。共有 10 位听者、12 首歌、173 个不同刺激窗和 1,730 个 EEG 窗。按听者和歌曲的组合整次划分，70 次播放训练、20 次验证、30 次测试，分别为 1,007、290、433 个 EEG 窗。各划分无共同播放。其他听者听到的同一音频窗可出现在训练集。本协议衡量已知曲库内的新播放。

每个测试查询提供正确歌曲和该次播放的所有候选音频向量。音频由同一个冻结的 LAION-CLAP 快照编码，减去训练集中该曲音频向量的均值，再归一化。EEG 模型输出一个 512 维查询，用余弦相似度排序。真实时间戳只用于标注和评分。

两条输入路径分别为各电极的频带功率和双任务 MoE 的有序时间向量。后者的共享底座按相同试次划分训练，再冻结共享路径，只训练窗定位门控、私有专家和投影。两条路径各有一个相同 EEG 输入的对照，直接预测是第几个时间位置，训练和评分均不使用音频嵌入。四组分别用三个随机种子训练 40 轮，按验证 Top‑1 选检查点，同分时选平均排名更高的检查点。

## 测试结果

| 方法 | 精确 Top‑1 | Top‑3 | 前后 8 秒以内 |
|---|---:|---:|---:|
| 均匀随机 | 6.93% | 20.79% | 19.82% |
| 频带功率预测时间位置 | 9.39% | 26.56% | 25.87% |
| 频带功率匹配音频 CLAP | 8.55% | 24.02% | 24.40% |
| MoE 向量预测时间位置 | 7.31% | 23.86% | 20.94% |
| MoE 窗专家匹配音频 CLAP | 7.39% | 21.48% | 20.32% |

表中为逐查询准确率的三个种子均值。Top‑3 是正确窗进入前三名。前后 8 秒以内允许命中前后一个窗，随机水平按歌的候选数量和首尾窗可选邻居计算。按歌等权、重采样 12 首歌时，MoE CLAP 相对随机的 Top‑1 差为 +0.51 个百分点，95% 区间为 −0.48 到 +1.55；相对时间位置对照的差为 +0.26 个百分点，区间为 −1.96 到 +2.50。区间反映歌曲间波动，数据仍共享听者和曲库。频带功率 CLAP 对时间位置对照的逐查询 Top‑1 差为 −0.85 个百分点。

使用起点已核验的实际刺激音频后，8 秒 CLAP 匹配仍未稳定超过时间位置对照。这组实验尚无证据支持将当前窗专家用作同试次的精确定位器。

## 复现

在上方链接的实验版本中，使用项目 Python 环境和现有的 MUSIN-G 原始目录、对齐核验、LP-MusicCaps 模型与 CLAP 快照。每次运行使用新的输出目录。

```text
python code/auditory_encoder/prepare_music_caption_alignment.py --data-root <数据根目录> --clap-dir <CLAP快照> --out <八秒缓存> --listeners 10 --windows-per-song 0 --first-second 0 --window-seconds 8 --hop-seconds 8
python code/auditory_encoder/train_music_caption_alignment.py --cache <八秒缓存> --out <底座目录> --split trial --architecture moe --tasks both --song-target audio --arms regional_csp --seeds 0 --epochs 24 --patience 6 --batch 96 --rank-loss correlation
python code/auditory_encoder/eval_aligned_audio_windows.py --cache <八秒缓存> --encoder-checkpoint <底座目录>/regional_csp_s0.pt --out <结果目录>
```

逐种子结果与每首歌曲成绩见 `musin_8s_window_feasibility/summary.json`。
