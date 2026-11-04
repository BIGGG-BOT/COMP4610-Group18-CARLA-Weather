# COMP4610 Group 18 晴雨通用检测与驾驶验证

最终候选是一个 **mixed_best.pt**，同一模型用于晴天和雨天。原始、晴天、雨天三个历史模型仅作研究对照；不同时部署三个检测器，也不按天气切换权重。

## 本轮实际成果

- 晴雨混合YOLO11n完成50轮微调，历史晴雨测试集mAP50–95分别为39.81%和39.76%。
- 完成120次驾驶验证：4模型×5类交互×2天气×3档目标速度（10/15/20 km/h）。这些是驾驶测试，不是驾驶策略训练。
- 在120次中，原始模型碰撞运行为1/30，混合模型为4/30。保留碰撞、超时与失败，不因混合模型是最终候选而预设它更安全。
- 另有28次开发试验、显式真值框替换及自动复测记录。自动诊断提供局部证据，仍需独立验证。

![四模型检测对比](results/next_stage/detection_comparison.png)

## 从这里开始

| 想做什么 | 打开什么 |
|---|---|
| 看最新驾驶结果 | [120次验证报告](results/next_stage/four_models_120/120次驾驶验证报告.md) |
| 安装并自己运行 | [组员接手说明](docs/QUICKSTART_组员接手.md) |
| 理解一个最终模型 | [模型与代码流程图](docs/MODEL_AND_CODE_FLOW.md) |
| 看模块替换证据 | [自动复测结果](results/next_stage/感知替换与自动复测.md) |
| 看原始碰撞图像与独立标签 | [碰撞样本](results/next_stage/车车碰撞图像与标签.md) |
| 看独立同步测速 | [检测器测速](results/next_stage/检测器测速.md) |
| 准备给老师汇报 | [讲解与问答](docs/下次汇报_讲解与问答.md) |

## 完整数据与模型

[Releases](https://github.com/BIGGG-BOT/COMP4610-Group18-CARLA-Weather/releases/tag/next-stage-20261105)提供两个文件：

- next-stage-assets.zip：完整1,200张配对图、标签、实例图及晴天、雨天、混合微调权重，解压到仓库根目录。
- next-stage-runs.zip：驾驶视频、逐帧日志、碰撞、关键帧、程序快照和诊断证据。主比较在full_runs，开发验证在development_runs。

第三方初始权重由prepare_assets.py从固定上游版本下载并校验。大文件通过Release交接，不混入Git历史。Release含文件哈希清单。视频为便于浏览器播放的H.264有损压缩副本，帧数、尺寸、帧率均核对，源视频与副本哈希见video_derivations.json；原始视频保留本机，图像和标签不重压缩。

## 代码入口

src/train_mixed_weather.py：混合微调与离线评价。
src/run_model_comparison.py：四模型驾驶验证，支持中断后--resume。
src/diagnose_run.py：日志候选分析。
src/diagnose_and_replay.py：复现碰撞并触发显式感知替换。
src/benchmark_detector.py：关闭CARLA后独立测速。

环境为Windows、Python 3.10、CARLA 0.9.15、CUDA版PyTorch 2.5.1及Ultralytics 8.3.40。安装和运行命令见接手说明。训练与仿真分时进行。

## 限制与下一位组员的工作

混合检测结果更均衡，但已暴露横向车辆碰撞；离线mAP不能替代驾驶验证。数据来自Town02静态布置，驾驶比较仍共用Town01路段；三个速度设置不是120条独立道路。等轮数不等于等更新预算，历史单天气选模方式不同，严格训练对照尚未完成。

后续可继续独立场景验证、侧向车辆数据与标注、诊断模块替换验证、控制修复消融。具体负责人由组内确认，不代填贡献。历史第二周结果保留在results/driving、results/training、media与docs；最新材料集中于results/next_stage。

本仓库为公开课程项目。CARLA、YOLO架构与初始权重属于已有资源；本组完成集成、数据、微调、测试和分析，使用了AI辅助。来源见MODEL_SOURCE.md和DATASET.md。

## 可直接查看的演示视频

- [混合模型雨天行人测试通过](media/next_stage/mixed_rain_pedestrian_pass.mp4)
- [混合模型雨天横向车辆碰撞](media/next_stage/mixed_rain_crossing_collision.mp4)
- [诊断实验中替换真值框后通过](media/next_stage/oracle_rain_crossing_pass.mp4)：仅用于诊断，不是模型已经修好的演示。
