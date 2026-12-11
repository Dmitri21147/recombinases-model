# ExpC 汇总（2026-12-10，val only，未做 test）

## 状态
- 数据修正：127 个 role-swapped 酶、127 行 PASTE attP/attB 互换，Kaggle 数据集 `zldeng275132/recombinase` v20（private）。修正后 train queries 50,423、val queries 1,634（修正前 50,522 / 1,656），train entries 29,213、full entries 32,864。
- **C1 已完成**：Kaggle `recombinase-exp-c1-50ep`，约 14:00 UTC 推送、17:48 UTC complete，无排队记录、无 repush、无报错。early stop 于 epoch 45（best epoch 40，patience 5）。
- **C2 未启动（阻塞）**：Kaggle quota 不足（见下），Modal GPU 因未绑支付方式被拒（`Please add a payment method to use T4 GPU functions`，L4 同）。Modal 数据已上传 Volume `recombinase-data`，CPU smoke 通过，启动脚本 `.local/modal_c2.py` 就绪。绑卡后可立即启动；或等 Kaggle quota 2026-12-12T00:00Z 刷新后在 Kaggle 推 `push_exp.py expC2`。

## Kaggle quota（GetAcceleratorQuotaStatistics 实测）
| 时点 | used | total | remaining | refresh |
|---|---:|---:|---:|---|
| 2026-12-10 ~16:49 UTC（C1 运行中，parent 核实） | 94,958s = 26.38h | 108,000s = 30h | 3.62h | 2026-12-12T00:00Z |
| 2026-12-10 17:48 UTC（C1 完成後复查） | 98,387s = 27.33h | 108,000s = 30h | **9,613s = 2.67h** | 2026-12-12T00:00Z |

C2 预计需 ~3.2h（epoch_seconds 口径）/ ~3.75h wall，剩余 2.67h 不足，且低于 3.2h 门槛，故不推 Kaggle。

## 主表（best_primary epoch，val；% 除注明外）
| run | best ep | hit@1 | hit@10 | hit@50 | hit@100 | hit@500 | recall@100 | MRR | median rank | role_acc | visible hit@100 | unseen hit@100 | cluster_hit@100 | LSR hit@100 | PASTE hit@100 | GPU h (epoch_s sum) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (train_val) | 30 | 3.32 | 7.31 | 18.66 | 29.41 | 54.65 | 21.61 | 0.051 | 329 | 67.75 | n/a | n/a | n/a | 45.46 (n=1003) | 4.75 (n=653) | 1.77 |
| A train_only | 28 | 2.17 | 9.12 | 26.81 | 41.12 | 63.41 | 29.70 | 0.051 | 158.5 | 65.64 | 59.10 (n=736) | 26.74 (n=920) | 69.81 | 60.12 | 11.94 | 1.84 |
| B1 phase1 | 27 | 2.29 | 10.08 | 32.61 | 45.83 | 67.69 | 33.12 | 0.056 | 132 | 72.04 | 62.77 | 32.28 | 75.36 | 63.61 | 18.53 | 2.32 |
| B1 cont (+20ep) | 15（累计45） | 4.29 | 14.43 | 37.26 | 52.36 | 71.38 | 38.26 | 0.080 | 92 | 74.52 | 66.98 | 40.65 | 81.34 | 67.30 | 29.40 | 1.55 |
| **C1 修正数据 50ep 单程** | **40**（停于45） | **3.73** | **12.61** | **34.88** | **48.90** | **69.77** | **36.33** | **0.073** | **111.5** | **73.81** | **64.75 (n=732)** | **36.03 (n=902)** | **79.93** | **64.61 (n=1003)** | **23.93 (n=631)** | **3.16** |
| C2 = C1 + w_uni=w_clu=0.1 | 待跑 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

注：C1 best_primary 与 best_unseen 同为 epoch 40。C1 vs B1_cont 混杂因素：数据修正（127 行）、单程 50ep cosine（lr 峰值 8e-4、warmup 5%，early stop 45ep 时 lr 未退火完）vs 30+20 两段（cont lr 峰值 4e-4 重启）、val 分母 1,634 vs 1,656（PASTE 631 vs 653、visible 732 vs 736、unseen 902 vs 920）。C1 全面低于 B1_cont（hit@100 -3.46pp、PASTE -5.47pp、unseen -4.62pp），但高于 B1 phase1（+3.07pp）；单程长 schedule 未复现两段重启收益，或修正数据使 val 略难，尚不能归因。C2 vs C1 为单因素 loss 权重对照（同数据同 schedule）。

## C1 轨迹 hit@100 (%)
| ep | 1 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45(last) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 1.04 | 2.88 | 16.28 | 24.24 | 37.94 | 43.21 | 44.49 | 47.49 | 48.90 | 48.41 |
| PASTE | 0.00 | 0.63 | 0.63 | 5.71 | 10.30 | 16.32 | 16.96 | 23.14 | 23.93 | 24.25 |
| unseen | 1.33 | 0.89 | 7.10 | 15.30 | 23.84 | 29.16 | 30.38 | 34.92 | 36.03 | 36.03 |
| role_acc | 49.27 | 52.08 | 58.51 | 63.65 | 66.59 | 68.24 | 71.54 | 73.75 | 73.81 | 74.42 |

## C1 grad shares（epoch mean，main/role/uni/clu）
ep1 0.144/0.137/0.410/0.310；ep5 0.177/0.048/0.488/0.288；ep10 0.270/0.072/0.419/0.238；ep20 0.465/0.088/0.268/0.179；ep30 0.517/0.087/0.231/0.165；ep40 0.581/0.098/0.157/0.164。早期 uni+clu 合计 ~0.72–0.78 梯度份额，主任务被压制——C2 降 w_uni/w_clu 至 0.1 的动机成立与否待 C2 验证。

## C1 核验
- config：train_only、hard_negative_weight=2.0、curriculum easy_quantile=0.5/easy_mix=0.5、epochs=50、early_stop_patience=5、lr=8e-4、w 全部 1.0、SaProt full_mean、DNA mean、MLP、softplus、batch 1024、fp16、seed 42。
- 产物 `output/expC1_50ep/runs/expC1/`：best_primary.pt / best_unseen.pt / last.pt（各 ~47MB）、history.json（45 ep）、final_metrics.json（best_epoch=40, stopped_epoch=45）、config.json、val_per_query_best(.npz/_unseen，n=1634)、exposure_counts.npz（mean=45, min=26, max=77, zero=0）；kernel.log 在 `output/expC1_50ep/`。跳过 best_hit*.pt 与 per-epoch npz。
- GPU 时间：epoch_seconds sum = 3.16h（45 ep）；kernel wall 约 3.75h（log 末条 13,500s）。
- Modal smoke（C2 准备）：Volume `recombinase-data` 三文件齐全（final_table 11.4MB / saprot_embeddings 596.4MB / clusters 1.15MB）；corrected-data check OK；train entries 29,213、val 1,634、visible frac 0.448；app ap-7ynsWRtAeKhs54fvEwqM9h，日志 `.local/modal_smoke3.log`。Modal 费用至今 $0.00（billing summary）。

## 待办
1. C2 启动二选一：Modal 绑支付方式后 `modal run .local/modal_c2.py --mode train`（T4，预估 ~$2.1–2.4）；或 12-12 08:00 CST quota 刷新后 Kaggle `push_exp.py expC2`。
2. C2 完成後下载 `output/expC2_lossweights/`，补全本表并写深度分析 `~/workspace/goals/saprot-recombinase-att-retrieval-model/files/expC_deep_analysis_2026-12-11.md`。
3. 不做 test eval、不 commit GitHub、C2 之外不启动新训练。
