# 双 Orin Nano 实车上机部署与联调手册

> 本文档面向 **Nano-A (`nano3`, 自瞄板)** 与 **Nano-B (`nano4`, 导航决策板)** 的首次上机部署与日常更新（同时适用于复用了 `rv_*` 自瞄栈的步兵 `nano1` / 重装 `nano2`）。
>
> **铁律**：请严格按顺序执行，**务必在完成拉代码、Docker 构建与所有依赖安装之后，再在赛前封车阶段执行禁用无线脚本**！

---

## 1. 联网与代码同步

确认板子已联网（实验室 Wi-Fi `RoboVigor_5G` 或宿主机 USB-C 网络共享），然后拉取最新代码：

```bash
cd ~/robovigor-2027-sentry
git status
git pull
```

> **若实验室 Wi-Fi 信号弱/搜不到，使用宿主机 USB-C 应急共享网络**：
> 1. **宿主机 (Ubuntu)**：将 USB 网卡连接（对应 `192.168.55.100/24`）设为共享且锁定 IP，并放行 Docker 的 `FORWARD` 拦截：
>    ```bash
>    nmcli connection modify "<USB连接名>" ipv4.method shared ipv4.addresses 192.168.55.100/24
>    nmcli connection up "<USB连接名>"
>    sudo iptables -I FORWARD 1 -i <USB网卡名> -j ACCEPT
>    sudo iptables -I FORWARD 1 -o <USB网卡名> -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT
>    sudo iptables -t nat -C POSTROUTING -s 192.168.55.0/24 ! -d 192.168.55.0/24 -j MASQUERADE 2>/dev/null || \
>      sudo iptables -t nat -A POSTROUTING -s 192.168.55.0/24 ! -d 192.168.55.0/24 -j MASQUERADE
>    ```
> 2. **Orin Nano 端**：为 USB 桥 `l4tbr0` 配置临时 DNS：
>    ```bash
>    sudo resolvectl dns l4tbr0 223.5.5.5 8.8.8.8
>    sudo resolvectl domain l4tbr0 '~.'
>    ping -c 2 github.com
>    ```

---

## 2. 宿主机内核 DDS 缓冲区调大（必做，一次性）

`docker/cyclonedds.xml` 强制要求 UDP 接收缓冲区至少 `4MB`（`SocketReceiveBufferSize min="4MB"`），否则所有 ROS 2 节点都会报 `rmw handle is invalid` 并无限重启。

在 **Nano-A 与 Nano-B 宿主机**均执行一次（永久生效，不影响 Wi-Fi）：

```bash
sudo tee /etc/sysctl.d/99-robovigor-dds.conf << 'EOF'
net.core.rmem_max = 26214400
net.core.rmem_default = 4194304
net.core.wmem_max = 26214400
EOF
sudo sysctl --system
```

验证：`sysctl net.core.rmem_max` 应输出 `26214400`。

---

## 3. 安装宿主机 udev 硬件规则（必做，一次性）

`scripts/host/99-robovigor.rules` 负责固定 `/dev/rv_gimbal`、`/dev/rv_chassis` 串口软链，并将大恒相机 USBFS 缓存扩容至 `1000MB`：

```bash
cd ~/robovigor-2027-sentry
sudo cp scripts/host/99-robovigor.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

**插上硬件后验证**：
- 云台/底盘串口：`ls -l /dev/rv_gimbal`（或 `/dev/rv_chassis`），应指向 `/dev/ttyACM*` 或 `/dev/ttyUSB*`。
- 大恒相机：`cat /sys/module/usbcore/parameters/usbfs_memory_mb` 应输出 `1000`。

> **若插上下位机后只看到 `/dev/ttyACM0` 但没有 `/dev/rv_gimbal`**：
> 用 `udevadm info -a -n /dev/ttyACM0 | grep -m 4 -E 'idVendor|idProduct|serial'` 查看该主控实际的 `idVendor` 与 `idProduct`（例如部分自定义固件为 `1209:0001` 而非默认 `0483:5740`），向 `/etc/udev/rules.d/99-robovigor.rules` 追加对应规则后重载即可。

---

## 4. 首次构建 Docker 镜像

在板子仓库根目录下按角色构建（仅首次较慢，需拉取 Jetson 基础镜像与 ROS 2 依赖）：

```bash
# Nano-A (自瞄板 / 步兵 / 重装)
docker compose -f docker/docker-compose.yml --profile vision build

# Nano-B (哨兵导航决策板)
docker compose -f docker/docker-compose.yml --profile nav build
```

> **日常开发无需重 build**：
> - `docker-compose.yml` 已将 `src/`、`models/`、`data/` 挂载进容器，且构建使用 `--symlink-install`。
> - 仅修改 Python 代码、YAML 参数或 launch 文件：`git pull` 后直接 `docker restart rv_nano_a_vision` 即可生效。
> - 修改了 C++ 或 `rv_interfaces` `.msg`：进容器执行一次 `colcon build --symlink-install` 增量编译。
> - 切勿随意执行 `docker system prune -a`（会删掉基础镜像）；如需清理无用中间层仅用 `docker image prune -f`。

---

## 5. Nano-A 专属：安装大恒相机 SDK、模型权重与标定参数

### 5.1 安装大恒 ARM64 Galaxy SDK 与 `gxipy`
大恒 Linux ARM64 SDK 为闭源安装包，未内置在公开 apt/pip 源中：

1. 在电脑打开大恒官网下载中心（[https://www.daheng-imaging.com](https://www.daheng-imaging.com) → 下载中心 → 软件 → 操作系统选 **ARM Linux**），下载 `Galaxy Linux-armhf-Gige-U3 SDK`（新版 V2.4+ 压缩包内同时包含 `Galaxy_Linux-arm64_*` 驱动与 `Galaxy_Linux_Python_*` 接口）。
2. 将解压后的目录传到板子的 `~/robovigor-2027-sentry/data/galaxy_sdk/`（容器内自动挂载为 `/ws/data/galaxy_sdk/`）：
   ```bash
   ssh robovigor@192.168.55.1 "mkdir -p ~/robovigor-2027-sentry/data/galaxy_sdk"
   scp -r <本地解压目录>/* robovigor@192.168.55.1:~/robovigor-2027-sentry/data/galaxy_sdk/
   ```
3. 启动容器并在容器内安装底层驱动 (`libgxiapi.so`) 与 `gxipy`，完成后可 `docker commit` 固化回 `robovigor/sentry-2027-vision:jp621`：
   ```bash
   # 在容器内执行
   cd /ws/data/galaxy_sdk/Galaxy_Linux-arm64_*
   chmod +x Galaxy_camera.run && ./Galaxy_camera.run
   ldconfig

   cd /ws/data/galaxy_sdk/Galaxy_Linux_Python_*/api
   python3 setup.py install

   # 验证驱动（插上相机应输出 (1, [{...}])）
   python3 -c "import gxipy as gx; dm = gx.DeviceManager(); print(dm.update_device_list())"
   ```

### 5.2 放入模型权重并编译 TensorRT `.engine`
`models/armor_detector/` 默认仅含 `labels_2027.yaml`：
1. 将训练好的 `.onnx` 权重拷入 `~/robovigor-2027-sentry/models/armor_detector/`，并在 `src/rv_autoaim/config/sentry_autoaim.yaml` 中核对 `detector.model_path`。
2. 在 `rv_nano_a_vision` 容器内编译当前 Orin Nano 专属的 FP16 引擎（**严禁将 `.engine` 提交至 Git**）：
   ```bash
   docker exec -it rv_nano_a_vision bash scripts/build_trt_engine.sh models/armor_detector/<模型名>.onnx 1024
   ```

### 5.3 填入相机内参与实车外参
- 将标定得到的 `camera_matrix`、`dist_coeffs` 以及实车测量的 `cam_in_gimbal_flu_m`、`muzzle_in_gimbal_flu_m`、`yaw_zero_bias_rad`、`pitch_zero_bias_rad` 更新至 `src/rv_autoaim/config/sentry_autoaim.yaml`（并同步核对 `src/rv_camera/config/sentry_camera.yaml` 内参）。

---

## 6. 启动容器与硬件联调验收

### 6.1 启动服务
```bash
# Nano-A 自瞄板
docker compose -f docker/docker-compose.yml --profile vision up -d
docker logs -f rv_nano_a_vision

# Nano-B 导航决策板
docker compose -f docker/docker-compose.yml --profile nav up -d
docker logs -f rv_nano_b_nav
```

> **Nano-B 首次调试提示**：若尚未通过 `vcs import` 拉取 `third_party/third_party.repos` 中的雷达驱动与 Point-LIO，可先在容器内关闭雷达/LIO 单独测试决策与导航栈：
> `ros2 launch sentry_bringup nano_b_sentry.launch.py enable_mid360:=false enable_odin:=false use_point_lio:=false`

### 6.2 关键验收检查（Nano-A）
- **默认同进程直采模式（`direct_capture:=true`）**：不启动独立 `camera_node`，无 `/camera/image_raw` 话题。确认自瞄节点日志输出 `capture=direct_galaxy`，并检查云台串口状态话题：
```bash
# 查看自瞄节点日志确认已进入直采模式
docker logs rv_nano_a_vision | grep "capture=direct_galaxy"

# 进入容器检查话题与帧率
docker exec -it rv_nano_a_vision bash
ros2 topic list
ros2 topic hz /gimbal/state
```
- **如需按相机话题验收**：显式传入 `direct_capture:=false` 启动 `nano_a_vision.launch.py`（拉起独立 `camera_node`），再执行 `ros2 topic hz /camera/image_raw`。
- **有线网页调试画面**：将 `sentry_autoaim.yaml` 中 `web_monitor.enable` 临时设为 `true`（正式比赛改回 `false`），在电脑浏览器访问 `http://192.168.55.1:5000`（或 `http://192.168.10.1:5000`）。

---

## 7. 赛前封车与开机自启（最后一步！）

**仅在所有镜像构建、模型编译与实车调试全部完成后执行：**

1. **配置车内静态网口并永久禁用 Wi-Fi/蓝牙**（注意实车有线网卡名为 `enP8p1s0`，需显式指定 `--iface`）：
   ```bash
   # Nano-A (192.168.10.1)
   sudo bash scripts/host/setup_dual_nano_net.sh --role nano-a --iface enP8p1s0

   # Nano-B (192.168.10.2)
   sudo bash scripts/host/setup_dual_nano_net.sh --role nano-b --iface enP8p1s0
   ```
   验证：`rfkill list` 中 Wireless LAN 与 Bluetooth 均应显示 `Soft blocked: yes`。

2. **启用开机自启服务**：
   > 安装前请核对 `scripts/host/robovigor-sentry.service` 中的 `WorkingDirectory` 与 `ExecStart` 路径，确保与板子实际用户名（`/home/robovigor/robovigor-2027-sentry`）一致。
   ```bash
   sudo cp scripts/host/robovigor-sentry.service /etc/systemd/system/
   sudo sed -i 's|/home/zsssz|/home/robovigor|g' /etc/systemd/system/robovigor-sentry.service
   sudo systemctl daemon-reload
   sudo systemctl enable robovigor-sentry.service
   ```

---

## 常见上机排障速查

| 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `rmw handle is invalid` / `failed to increase socket receive buffer size` | 宿主机 `net.core.rmem_max` 低于 `cyclonedds.xml` 要求的 4MB | 执行本文档 **第 2 节** 调大 `rmem_max` 并重启容器 |
| `import cv2` 报 `AttributeError: _ARRAY_API not found` | `pip` 误装了 `numpy 2.x`，破坏 apt 版 OpenCV ABI | 容器内 `pip install "numpy<2"`（新版 `Dockerfile.jetson.vision` 已锁死 `"numpy<2"`） |
| 找不到 `/dev/rv_gimbal` 但存在 `/dev/ttyACM0` | 下位机 VID:PID 与默认 `0483:5740` 不一致 | 按 **第 3 节** 用 `udevadm info` 查真实 VID:PID 并追加 udev 规则 |
| `未找到模型权重文件: ...best_256n_legacy2026.onnx` | `models/armor_detector/` 尚未放入 `.onnx` 权重 | 按 **第 5.2 节** 拷贝权重并编译 `.engine` |
| `git pull` 报 `Could not resolve host: github.com` | Wi-Fi 未连上或 DNS 未配置 | 检查 `nmcli device status` / `resolvectl status`，或按 **第 1 节** 使用 USB-C 共享网络 |
