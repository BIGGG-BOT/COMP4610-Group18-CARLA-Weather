# 自动故障线索报告

结果：multiple_suspects
可疑模块：geometry_or_hazard_policy, hazard_decision, perception

这是规则筛查，不是自动确认根因。检测消失可能是遮挡；边界问题可能同时涉及几何与危险策略。

| 模块 | 时间/帧 | 证据 |
|---|---|---|
| perception | 6.75s / 14137 | All detections disappeared; visibility/occlusion must be checked before calling this a miss. |
| geometry_or_hazard_policy | 7.30s / 14148 | Nearby detection lies just outside reference corridor; geometry and policy are not separable from this evidence. |
| hazard_decision | 8.05s / 14163 | Brake/hazard released while moving; verify target clearance from video. |

下一步：固定相同配置，每次只替换一个模块复测；证据不充分保留无法确定。
