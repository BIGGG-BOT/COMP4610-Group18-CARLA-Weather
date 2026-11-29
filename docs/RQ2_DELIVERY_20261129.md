# RQ2 后续工作交付说明

日期：2026-11-29。基线：`3954cd3c262a5f7fd81cb7f540f53dc54fd95252`。

## 本次新增内容

| 文件 | 用途 |
| --- | --- |
| `src/rq2_reproduce.py` | 在临时观测副本重跑已发布v4，再用独立答案评分；保留多候选和无结论的分母 |
| `src/rq2_geometry_audit.py` | 对冻结版本的检测框/米制位置输出重算公式、检查对齐和源码快照，导出残差和连续时段 |
| `src/plot_rq2_audit.ps1` | 从审计输出绘制三个历史多候选案例的时间证据图，使用Windows自带图表库 |
| `src/rq2_preflight_v0916.py` | 在版本匹配的独立环境中启动、验证及清理自建CARLA服务，记录物理道路预检证据 |
| `src/rq2_route_inventory.py` | 按完整几何归并本地历史路线，并保留相对来源路径和输入哈希 |
| `src/test_rq2*.py` | 几何审计、评分/输入对齐和RPC重试的13项标准库测试 |

`preflight_town03_routes.validate` 仅增加可选交互列表，默认五类行为保持；原始模型、控制器、v4诊断规则与评分答案未修改。新增CI步骤运行RQ2测试。

## 复核命令

在仓库根目录使用Python运行。离线工具只需要标准库，不需要GPU、torch或CARLA；输出路径须使用未存在的新目录。

```powershell
python -m unittest discover -s src -p 'test_rq2*.py' -v
python src/rq2_reproduce.py --batch repair_runs/repair_diagnosis_20261105_v3 --output outputs/rq2_replay_new
python src/rq2_geometry_audit.py --batch repair_runs/repair_diagnosis_20261105_v3 --output outputs/rq2_geometry_new
python src/rq2_route_inventory.py --output outputs/rq2_routes_new.json
```

历史诊断证据需从仓库既有Release获取，按发布SHA-256清单核对后解压至上述批次目录。本提交不重复存放数据或权重。文件布局与详细结果见 [接手说明](RQ2_START_HERE.md)。

CARLA物理预检是另一条需要独立匹配环境的流程；原历史为0.9.15，本工具针对0.9.16，结果须单列。开始前检查实际依赖、client/server与资源，不要直接向已有采集环境安装完整训练requirements。预检命令和已观察限制见 [预检记录](RQ2_PREFLIGHT_20261128.md)。

## 核查边界

- 历史40/40复现一致与13/16定位是不同指标。原v4事后诊断使用仿真真值，普通模型驾驶不等于完全不使用真值的诊断。
- 几何审计不读取故障类型或注入时窗来判定残差，但所选历史案例已用于开发，不是新独立盲测。文件输入隔离不构成操作系统安全沙箱。
- 该版本先按针孔近似算出米制位置，注入分支再把横向输出加6m。公式重算可发现这一输出改变；它不能证明二维框正确、固定高度假设准确、真实位置精度或唯一碰撞根因。原评分器已有偏置签名核对，本工作扩展为全程核查，不宣称首次提出该思路。
- 原v4候选与定位成绩保持不变。没有新增独立故障注入准确率、驾驶安全性结论或模型训练结果。
- 现有13项单元测试仅验证所覆盖的逻辑与边界；物理预检不验证检测模型、完整前车刹车交互、天气画面或地理独立性。

下一轮配置仍是草案，见 [独立验证执行说明](RQ2_INDEPENDENT_VALIDATION.md)。新增工具与材料在AI辅助下整理，个人分工与课程披露由团队按实际参与核实。
