# 数据集说明

修复版在下述 Town02 历史数据之外新增 800 张图。Town01 的 60 组提供 600 张训练图，10 组提供 100 张验证图。Town03 的 10 组提供 100 张选模后评价用的确认图。每组五个视角分别在晴天和雨天采样，组内样本一并划分。最终训练与验证合计 1,360 张与 340 张。新增图保留 RGB、可见框标签和实例元数据，原始实例掩码在采集时未保存。[数据审核](results/repair/training_audit.json)

`repair-vehicle-collisions.zip` 单列 8 次自然车车碰撞的 32 张 RGB、同帧掩码与标签。这些是训练冻结后的分析样本。下载入口和哈希见[修复版 Release](https://github.com/BIGGG-BOT/COMP4610-Group18-CARLA-Weather/releases/tag/repair-20261105)与[资源清单](results/repair/release-checksums.json)。

## 构成

- CARLA 0.9.15，Town02
- ClearNoon与HardRainNoon
- 60种物体布置，每种10个附近相机视角
- 600对晴雨图像，共1,200张800×450 RGB图片
- 检测类别：车辆（0）和行人（1）

## 划分

每种天气包含380张训练图、120张验证图和100张测试图。按完整道路划分：11条道路用于训练、3条用于验证、3条用于测试。同一晴雨配对进入同一划分，减少相似场景泄漏。

正式数据共有2,139个车辆框和5,279个行人框，共7,418个标注框。框的数量不代表独立物体数量。

## 标签来源

RGB相机和CARLA实例分割相机使用相同位置、分辨率和模拟帧。程序从各实例可见像素生成最小包围框，再转换为YOLO格式。标签不是由YOLO预测生成。

## 质量检查

前两次采集因行人生成在地面以下而没有产生行人标签，已全部排除。修正高度后先采集12张探针图片确认，再生成正式数据。正式数据检查包括文件解码、标签边界、类别覆盖、道路隔离、晴雨相机位置和天气配置。

## 仓库样本

`data_samples/`保留3组测试样本：

- `clear/`：晴天RGB图
- `rain/`：相同场景的雨天RGB图
- `masks/`：CARLA实例图
- `labels/`：对应YOLO标签

完整1,200张数据通过仓库Release的`next-stage-assets.zip`提供。解压后先执行`src/prepare_assets.py --dataset assets/weather_paired_v3_20261016`重建本机路径。数据哈希与标签审核结果见`results/next_stage/reproduction_audit.json`。需要重新采集时使用`src/collect_weather_training.py`，采集参数与原始设计记录另存以便对照。

## 使用边界

该数据集适合小规模合成图像检测实验。它不能证明真实道路可靠性，也不能直接证明车辆能够避免碰撞。

## 追加碰撞开发样本

本轮另有晴雨各18张，共36张车车碰撞重放原始RGB及同帧实例标签，位于Release的capture_runs，少量样本见results/next_stage/collision_samples。它们未参与已有50轮训练和已完成的120次对比；未分配train/val/test。未来须按完整运行/场景隔离并补充新的确认场景。该数据与原1,200张天气数据单独管理。
