# 模型来源

修复版使用单份晴雨通用 `curriculum_best.pt`。从下述固定初始权重出发，冻结前 10 层并完成 50 轮检测训练。确认图在选模后评价。发布权重 SHA-256 为 `c2431c869acc3d077e0e429fec349ac0c615b8f2bf41006f102ecaf4005696b0`。[训练记录](results/repair/training_experiment.json)

- 初始权重：`yolo_carla_best.pt`
- 发布者：Jkdxbns
- Hugging Face：https://huggingface.co/jkdxbns/autonomous-driving-carla
- 关联GitHub：https://github.com/Jkdxbns/autonomous-driving-carla

初始权重属于第三方预训练模型，不是第18组训练的模型。本项目基于自制晴天、雨天及晴雨混合数据分别微调。微调权重通过仓库Release交接，Git历史不保存权重；初始权重由准备脚本直接从上游固定版本获取。

固定上游版本：`7a103e327c539dd8c67c1ec8e4aac4eb4be9c9a5`。

原始文件SHA256：`308f1508b149b63e3b48adfabd36fc60a6b9ad30df4c5fdc21135f1188552f96`。

使用 `python src/prepare_assets.py --download-original` 获取并校验。微调记录、类别范围和限制见 `results/next_stage/mixed_experiment.json` 及历史训练记录。权重仍依赖第三方预训练模型，不宣称从零训练。

关联开源项目声明采用MIT License。Ultralytics、CARLA及其他依赖仍适用各自许可条款。
