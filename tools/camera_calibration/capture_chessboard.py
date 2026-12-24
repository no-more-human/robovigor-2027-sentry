#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块职责：大恒工业相机 / USB 相机棋盘格标定采图工具 (capture_chessboard.py)
运行平台：PC 开发端或有线直连调试时的 Nano-A
用法说明：
  # 哨兵（相机倒装 180°，必须加 --rotate-180 与运行配置保持一致）：
  python3 tools/camera_calibration/capture_chessboard.py --out data/logs/calib_imgs --cols 9 --rows 6 --rotate-180
  # 普通正装相机（不旋转，默认或显式 --no-rotate-180）：
  python3 tools/camera_calibration/capture_chessboard.py --out data/logs/calib_imgs --cols 9 --rows 6 --no-rotate-180
  按键：[Space / s] 保存当前检测到角点的清晰原图，[q / ESC] 退出采图
"""
import argparse
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "rv_camera"))
from rv_camera.galaxy_driver import GalaxyCameraDriver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture chessboard images for camera calibration")
    parser.add_argument("--out", type=Path, default=ROOT / "data/logs/calib_imgs")
    parser.add_argument("--cols", type=int, default=9, help="Inner corners horizontally")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners vertically")
    parser.add_argument("--exposure-us", type=float, default=6000.0, help="Higher exposure for paper board")
    parser.add_argument("--serial-number", default="", help="Galaxy camera serial number")
    parser.add_argument("--webcam", type=int, default=-1, help="Use /dev/videoN if >= 0 instead of Galaxy")
    parser.add_argument(
        "--rotate-180",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Rotate captured image 180 deg (enable for upside-down mounted sentry camera)",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pattern = (args.cols, args.rows)
    saved = 0

    cap = None
    galaxy = None
    if args.webcam >= 0:
        cap = cv2.VideoCapture(args.webcam)
    else:
        galaxy = GalaxyCameraDriver(
            serial_number=args.serial_number,
            exposure_us=args.exposure_us,
            fps=30.0,
            rotate_180=bool(args.rotate_180),
        )
        galaxy.start()

    print(f"[CalibCapture] Saving {pattern} chessboard frames to {args.out}. Press 's' to save, 'q' to quit.")
    try:
        # 无设备时也需要活动窗口接收退出按键。
        if galaxy is not None:
            cv2.namedWindow("RoboVigor Chessboard Capture")
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    continue
                if args.rotate_180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
            else:
                frame, _ = galaxy.get_frame()
                if frame is None:
                    if (cv2.waitKey(5) & 0xFF) in (ord("q"), 27):
                        break
                    continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern, None)
            vis = frame.copy()
            if found:
                cv2.drawChessboardCorners(vis, pattern, corners, found)
            cv2.putText(
                vis,
                f"Saved: {saved} | Found: {found}",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0) if found else (0, 80, 255),
                2,
            )
            cv2.imshow("RoboVigor Chessboard Capture", vis)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord(" ")) and found:
                img_file = args.out / f"calib_{saved:03d}.png"
                cv2.imwrite(str(img_file), frame)
                saved += 1
                print(f"  -> Saved {img_file}")
    finally:
        if cap is not None:
            cap.release()
        if galaxy is not None:
            galaxy.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
