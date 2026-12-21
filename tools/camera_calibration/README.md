# `tools/camera_calibration/` —— 工业相机标定工具链

1. **生成打印图纸**：运行 `python3 assets/calibration_boards/generate_calib_board.py`，用 A4 纸 100% 比例打印 `chessboard_9x6_25mm.svg`，并用卡尺实测单格毫米边长。
2. **多姿态采图（15~25 张，覆盖画面四角与不同倾角）**：
   > 注意：采图工具从 `0000.png` 开始编号覆盖，切换旋转方向前请**新建或清空目标目录**，避免新旧方向图片混在同一个目录里参与解算。
   - 哨兵实车（相机倒装 180°，**必须加 `--rotate-180`** 使采图方向与 `sentry_camera.yaml` 一致，建议使用独立空目录 `data/logs/calib_imgs_rot180`）：
     ```bash
     python3 tools/camera_calibration/capture_chessboard.py --out data/logs/calib_imgs_rot180 --cols 9 --rows 6 --rotate-180
     ```
   - 普通正装相机（不旋转，省略该参数或显式传 `--no-rotate-180`，使用独立空目录）：
     ```bash
     python3 tools/camera_calibration/capture_chessboard.py --out data/logs/calib_imgs_normal --cols 9 --rows 6 --no-rotate-180
     ```
3. **解算内参矩阵 `K` 与畸变系数 `D`**（确保重投影误差 `RMS < 0.35 px`，`--img-dir` 需与第 2 步目录一致）：
   ```bash
   python3 tools/camera_calibration/calibrate_intrinsics.py --img-dir data/logs/calib_imgs_rot180 --square-mm 25.0
   ```
   将输出的 `camera_matrix` 与 `dist_coeffs` 填入 `src/rv_camera/config/sentry_camera.yaml` 和 `src/rv_autoaim/config/sentry_autoaim.yaml`。
