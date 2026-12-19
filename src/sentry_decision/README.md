# sentry_decision

当前仅保留 Python 包结构。actions、conditions 和 trees 待实现，尚未注册决策节点。

Nano-B 与仿真入口均不启动战术行为树。可以通过 Nav2 的 /navigate_to_pose 接口发送目标点。
原决策架构文档仅作设计参考。恢复自主决策时需补齐节点、策略参数和启动文件，并重新接入两个入口。
