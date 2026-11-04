# 组员从这里开始

## 先看什么

1. README.md：目前实际完成的结果和证据入口。
2. docs/NEXT_STAGE_PLAN.md：为什么做、做到哪里、剩下什么。
3. results/next_stage/：最新训练、驾驶清单、自动诊断和图表（以实际上传内容为准）。
4. 本页：自己运行的步骤。所有命令从仓库根目录执行。

## 安装环境

Windows、Python 3.10、CARLA 0.9.15服务端，推荐NVIDIA 8GB显存。
训练和CARLA分时运行。先安装CUDA版PyTorch，再安装其余依赖。

```powershell
py -3.10 -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"
```

若只查看历史结果、跑离线诊断测试，不需要启动CARLA；诊断程序只用Python标准库。

```powershell
py -3.10 -m unittest discover -s src -p test_diagnosis.py -v
```

## 获取数据与模型

到仓库Releases下载 next-stage-assets.zip，解压到仓库根目录。目录应出现assets/weather_paired_v3_20261016和src/models。完整数据、单天气及混合微调权重存放在Release，不混入Git历史。assets_checksums.json列出文件哈希。

```powershell
.venv/Scripts/python.exe src/prepare_assets.py --download-original --dataset assets/weather_paired_v3_20261016
```

初始权重从固定的Hugging Face版本下载并校验SHA256，不会静默改用别的YOLO模型。先前生成的绝对数据路径在这里重建，因此无需拥有原作者电脑目录。

## 复现混合微调

关闭CARLA服务端后执行。输出目录必须是新目录，防止覆盖证据。

```powershell
.venv/Scripts/python.exe src/train_mixed_weather.py --dataset assets/weather_paired_v3_20261016 --weights src/models/yolo_carla_best.pt --output training_runs/my_mixed_50
```

只审核数据/生成路径而不训练，可加 --prepare-only。50轮是训练轮数，不是驾驶次数。混合组有两倍训练图片，所以当前等轮数比较还不是等更新预算实验。更严格的实验下一位组员继续完成。

## 运行驾驶与诊断

先手动启动CARLA 0.9.15服务端，默认localhost:2000；不要同时开另一份同步仿真脚本。

```powershell
.venv/Scripts/python.exe src/run_extended_scenarios.py --weights src/models/mixed_best.pt --scenario stationary_vehicle --weather HardRainNoon --output-root outputs/my_first_case
```

运行结束后，打开新生成子目录中的summary.json、drive.mp4、driving_log.csv。记录summary.status：completed、safe_stop、collision、timeout、left_route或error。命令返回0表示有效试验，不代表避碰成功。safe_stop仅用于静止障碍任务；路线完成另计。

```powershell
.venv/Scripts/python.exe src/diagnose_run.py --run outputs/my_first_case/实际生成的运行子目录
```

需要将上例最后路径替换为实际子目录。分析产生diagnosis.md和diagnosis.json；多候选和无法确定是允许的结果，不能擅自改为唯一根因。

## 一次执行配对测试

```powershell
.venv/Scripts/python.exe src/run_next_stage.py --original src/models/yolo_carla_best.pt --mixed src/models/mixed_best.pt --output outputs/my_paired_suite --fault-trials --repair-cases
.venv/Scripts/python.exe src/validate_next_stage.py --batch outputs/my_paired_suite
.venv/Scripts/python.exe src/summarize_next_stage.py --batch outputs/my_paired_suite
```

主比较20次=5类×2天气×2模型；另有4次注入与4次S04控制器对比，共28次。--smoke可先只运行晴天。故障窗口和控制变体会写入config，但诊断程序不读取这些答案。

## 每次交接要留下什么

提交代码、配置、结果CSV/JSON、诊断及简短结论；大视频和数据走Release。不要提交环境目录、缓存、密钥或全部中间权重。
完整运行文件留在outputs，以run_directory定位。组员使用新的输出目录，别覆盖前一位的结果。

## 一个最终模型与三个对照模型的120次驾驶验证

老师要求的最终交付是一个适应晴雨的模型：mixed_best.pt。original、clear、rain只在研究比较中运行，不是最终系统同时加载三个模型。

```powershell
.venv/Scripts/python.exe src/run_model_comparison.py --original src/models/yolo_carla_best.pt --clear src/models/clear_best.pt --rain src/models/rain_best.pt --mixed src/models/mixed_best.pt --output outputs/my_120_trials
```

4模型×5类交互×2天气×3档真实车速（10/15/20 km/h）=120次驾驶测试。它不是120轮驾驶控制训练，也不是三个模型的权重直接相加。中断后使用同样命令并加 --resume，可跳过已完成案例、重新执行程序异常项。

最终候选模型用一份mixed_best.pt在两种天气运行。检测器使用一次前向计算，未采用多模型投票。

故障注入视频显示的是原始YOLO框，控制器实际接收的注入后检测记录以detections.csv为准。不要将原始画面中的检测框误认为注入时的控制输入。

## 长批次推荐使用自动管理服务端的入口

本轮长时间运行曾出现CARLA进程退出；采用分批重启与中断恢复继续验证，已完成结果不覆盖。

使用此入口前先关闭手动启动的CARLA，让2000端口空闲。把server-exe改为自己实际安装路径；脚本仅管理自己启动的服务，每15次测试重启一次。

```powershell
.venv/Scripts/python.exe src/run_owned_comparison.py --server-exe D:/CARLA_0.9.15/WindowsNoEditor/CarlaUE4.exe --original src/models/yolo_carla_best.pt --clear src/models/clear_best.pt --rain src/models/rain_best.pt --mixed src/models/mixed_best.pt --output outputs/my_120_trials
```

再次执行同一命令会从已完成案例继续。碰撞、超时属于有效结果，不自动重跑挑选成功；程序异常项保留日志后重试。服务端入口不会结束其他已运行的CARLA。

## 生成120次比较的报告

```powershell
.venv/Scripts/python.exe src/report_model_comparison.py --batch outputs/my_120_trials --output results/my_comparison
```

报告先检查120个唯一案例、无未解决程序异常、相机帧对齐、天气与程序快照，再汇总结果。改了模型、控制器或场景后使用新输出目录，不把新协议恢复到旧批次。

## 重放并采集原始图像和独立标签

CARLA已启动且无其他同步任务时：

```powershell
.venv/Scripts/python.exe src/run_collision_capture.py --weights src/models/mixed_best.pt --scenario vehicle_crossing --weather HardRainNoon --speed 15 --output-root outputs/my_capture
.venv/Scripts/python.exe src/verify_visible_misses.py --run outputs/my_capture/实际生成子目录
```

真值只用于标注和事后核查，控制仍用YOLO。每0.5秒保存原始RGB、实例PNG、YOLO格式标签及哈希。新数据按完整运行分组后再考虑训练和确认测试；相邻帧不随机拆开。渲染instance_id不直接当actor.id使用。
