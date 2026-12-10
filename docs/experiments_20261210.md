# Recombinase 实验链汇总（2026-12-10，val only，未做 test）

## 里程碑
- ESM-2 kernel `recombinase-train-esm2`：等待至 06:05 UTC complete，未干预。
- CPU smoke v1/v2/v3 `recombinase-exp-smoke`：OK。train entries=29213，full=32864，hard_neg_frac=0.004332，val visible frac=0.4444（736/1656），nearest_id mean=0.7476。v3 显式验证 curriculum_easy_quantile=0.5、curriculum_easy_mix=0.5（epoch1 eligible=32094，mean_identity_sampled=0.6679 vs all=0.6362）。
- A `recombinase-exp-a-trainonly`：train_library=train_only，其余 baseline；30 epoch 跑满，best epoch 28。
- B 选择：A 明显优于 baseline，故 B 用 expB1（train_only），不用 expB1tv。
- B `recombinase-exp-b1-curriculum`：phase1 curriculum(easy_quantile=0.5, easy_mix=0.5, easy 10ep + relax 10ep) + hard_negative_weight=2.0，30ep、early_stop_patience=0；cont 从 expB1/last.pt（epoch30）init，curriculum=false、hard_negative_weight=2.0、20ep、lr peak 4e-4。B 排队约 42 min，09:05 UTC 开始运行，13:39 UTC complete，无 repush。

## 主表（best_primary epoch 的 val 指标；% 除注明外）
| run | best ep | hit@1 | hit@10 | hit@50 | hit@100 | hit@500 | recall@100 | MRR | median rank | role_acc | visible hit@100 (n=736) | unseen hit@100 (n=920) | cluster_hit@100 | LSR hit@100 (n=1003) | PASTE hit@100 (n=653) | GPU h (epoch_seconds sum) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (train_val) | 30 | 3.32 | 7.31 | 18.66 | 29.41 | 54.65 | 21.61 | 0.051 | 329 | 67.75 | n/a | n/a | n/a | 45.46 | 4.75 | 1.77 |
| A train_only | 28 | 2.17 | 9.12 | 26.81 | 41.12 | 63.41 | 29.70 | 0.051 | 158.5 | 65.64 | 59.10 | 26.74 | 69.81 | 60.12 | 11.94 | 1.84 |
| B phase1 (curriculum+hardneg) | 27 | 2.29 | 10.08 | 32.61 | 45.83 | 67.69 | 33.12 | 0.056 | 132 | 72.04 | 62.77 | 32.28 | 75.36 | 63.61 | 18.53 | 2.32 |
| B cont (+20ep, lr4e-4) | 15 (累计45) | 4.29 | 14.43 | 37.26 | 52.36 | 71.38 | 38.26 | 0.080 | 92 | 74.52 | 66.98 | 40.65 | 81.34 | 67.30 | 29.40 | 1.55 |

注：baseline 无 visible/unseen/cluster 字段（旧代码），记 n/a；A/B 的 visible/unseen 来自 history 与 val_per_query_best.npz 一致。B phase1 best_primary 与 best_unseen 同为 epoch27；B cont best_primary epoch15，best_unseen epoch17（unseen=40.98%，overall=52.29%，PASTE=29.10%）。A 无 best_unseen/grad-share（A 推送后才加入）；A history 中 unseen 最高为 epoch27 的 27.07%（overall 40.94%）。

## A 预注册判据
- PASTE hit@100：4.75% -> 11.94%（+7.20pp）✅
- unseen-enzyme hit@100：baseline 无此指标，A=26.74%（best epoch28；最高 epoch27=27.07%），无直接对照 ⚠️
- overall guardrail：29.41% -> 41.12%（+11.71pp，远超 -0.5pp 容忍）✅
- 结论：train_only 成功，B 采用 train_only（expB1）。

## B phase1 epoch30（cont 起点，单独报告）
hit@100=45.17%，hit@10=9.90%，PASTE=18.38%，LSR=62.61%，unseen=31.85%，visible=61.82%，cluster=75.00%，role_acc=72.52%，MRR=0.058，median rank=134。cont best 相对此起点 overall +7.19pp、PASTE +11.02pp、unseen +8.81pp。

## 轨迹 hit@100 (%)
| run | ep1 | ep5 | ep10 | ep15 | ep20 | ep25 | ep30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.18 | 1.03 | 6.28 | 17.33 | 26.39 | 28.44 | 29.41 |
| A | 0.85 | 1.45 | 5.31 | 21.07 | 34.90 | 39.25 | 41.00 |
| B phase1 | 0.72 | 3.02 | 18.96 | 33.33 | 40.28 | 44.44 | 45.17 |
| B cont | 42.81 | 47.28 | 49.88 | 52.36 | 52.05 | - | - |

## 设计/日志核验
- [library] A/B 均为 train_library=train_only train_entries=29213 full_entries=32864；A hard_negative_weight=1.0 curriculum=False；B phase1 =2.0/True，cont =2.0/False。
- Curriculum exposure（B phase1 exposure_counts.npz）：mean=30，min=11，max=57，p5/p50/p95=19/30/41，zero=0；epoch1 unique=30483，至 epoch17 累计覆盖全部 50522。epoch20 quantile=1.0 时仍有放回采样（unique=31840），epoch21 起 plain shuffle（unique=50522）。
- Grad shares（epoch mean，main/role/uni/clu）：B phase1 ep1=0.137/0.118/0.441/0.304，ep16=0.394/0.082/0.315/0.209，ep30=0.493/0.112/0.193/0.203；cont ep20=0.562/0.104/0.162/0.171。A 无此字段。
- Role-swap 审计（127 enzymes swapped，0.56% train rows）：按要求未改数据，A/B 单因素对照保持；修复推迟至 B1 后。
- 下载保留 best_primary.pt、best_unseen.pt（B）、last.pt、history.json、final_metrics.json、config.json、val_per_query_best(.npz/_unseen)、exposure_counts.npz、kernel.log；跳过 best_hit*.pt 与 val_per_query_epoch*.npz。

## 路径
- output/exp_smoke/、output/exp_smoke_v2/、output/exp_smoke_v3/（kernel.log）
- output/expA_trainonly/runs/expA/ + output/expA_trainonly/kernel.log
- output/expB1_curriculum/runs/expB1/、output/expB1_curriculum/runs/expB1_cont/ + output/expB1_curriculum/kernel.log
