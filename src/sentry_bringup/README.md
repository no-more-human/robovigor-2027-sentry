# `sentry_bringup` —— 实车双 Orin Nano 分板总启动包

本包不包含业务算法，仅提供两块小电脑开机自启的顶层 Launch 入口：
- `launch/nano_a_vision.launch.py`：运行在 **Nano-A (`192.168.10.1`)**，一键拉起 `rv_camera + rv_autoaim + rv_serial(gimbal_bridge)`。
- `launch/nano_b_sentry.launch.py`：运行在 **Nano-B (`192.168.10.2`)**，一键拉起 `sentry_description + rv_serial(chassis_bridge) + sentry_sensors + sentry_perception + sentry_localization + sentry_navigation`。导航测试时由独立保护节点持续请求禁火，不加载战术决策。
