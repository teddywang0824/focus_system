# Focus System

輕量、邊緣運算的學習專注度輔助工具。系統會先進入動態校準期，收集使用者自然學習姿態，再用校準出的合法專注區判定後續頭部姿態是否仍在專注範圍內。

## 功能

- 使用 MediaPipe Face Mesh 擷取臉部關鍵點。
- 使用 OpenCV `solvePnP` 估算 Pitch、Yaw、Roll。
- 啟動後先校準 60 至 120 秒，可用參數調整。
- 自動建立一到兩個合法專注區，支援看螢幕與低頭閱讀/書寫。
- 使用時間閥值降低短暫轉頭、伸展、思考造成的誤判。
- 僅輸出結構化事件，不儲存影像、不上傳影像。

## 安裝

```powershell
uv sync --dev
```

專案使用 `.python-version` 指定 Python 3.11，避免安裝到只支援新版 Tasks API 的 MediaPipe 版本。Raspberry Pi 建議使用 64-bit Raspberry Pi OS。若 `opencv-python` 在 Pi 上安裝較慢，可改用系統套件或 headless 版本。

## 執行

```powershell
uv run focus-system --calibration-seconds 90 --absence-threshold-seconds 12
```

或直接用 Python module：

```powershell
uv run python -m focus_system.app
```

## 測試

```powershell
uv run pytest
```

按 `q` 離開視窗。若使用無桌面環境，加入 `--no-display`。

## 隱私

影像幀只在記憶體中即時處理。系統不寫入影像檔、不錄影、不上傳網路；終端機只輸出時間戳記、狀態與頭部姿態角度。

## 系統架構與程式碼解析

本系統包含了精確的 3D 眼球追蹤（Gaze）、疲勞偵測、長期分心頻率監控等進階功能。
詳細的核心模組解說與系統運行生命週期（Workflow），請參考：
👉 **[Focus System 系統程式碼解析與運行原理](focus_system_analysis.md)**
