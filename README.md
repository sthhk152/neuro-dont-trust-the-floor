# 🧠 Neuro Don't Trust The Floor

> 使用 **Neuroevolution（神經演化）** 訓練 AI 挑戰陷阱型 2D 平台遊戲《Don't Trust The Floor》的完整專題實作，包含 `uv` 虛擬環境建置、Pygame 即時演化視覺化、最佳基因回放，以及專題小論文 PDF。

- **展示頁面（GitHub Pages）**：https://sthhk152.github.io/neuro-dont-trust-the-floor/showcase.html
- **線上試玩原版遊戲**：https://sthhk152.github.io/neuro-dont-trust-the-floor/
- **專題小論文 PDF**：[neuroevolution_paper.pdf](neuroevolution_paper.pdf)

---

## 📌 專案簡介

《Don't Trust The Floor》是一款受《Level Devil》啟發的 5 關卡陷阱平台跳躍遊戲，充滿各種欺騙性機關：
1. **Level 1**：踩踏後會掉落的假地板 ＋ 接近後會長腳逃跑的終點旗幟
2. **Level 2**：平台中段突發彈出的隱藏尖刺
3. **Level 3**：通過中段後秘密**反轉左右控制鍵**
4. **Level 4**：持續下降的天花板 ＋ 封閉右牆（需**向左走出螢幕邊界**傳送至右側）
5. **Level 5**：結合空隙跳躍與掉落陷阱地板

本專案將原 HTML5 Canvas 遊戲物理完整移植至 Python（`game.py`），並透過**前饋式多層感知器（MLP）＋ 基因演算法（Genetic Algorithm）**，在不需要標註資料與梯度下降的情況下，讓 AI 自主演化出閃避陷阱與通關策略。

---

## 🏗️ 檔案結構

| 檔案 | 說明 |
| :--- | :--- |
| `index.html` | 原版 HTML5 Canvas 陷阱平台遊戲 |
| `showcase.html` | GitHub Pages 專題展示頁面（整合遊戲試玩、演化曲線與小論文） |
| `game.py` | Python 物理引擎與 5 關環境移植（提供 13 維感測輸入） |
| `neuroevolution.py` | `13 → 16 → 12 → 3` 神經網路與基因演算法（菁英保留、錦標賽選擇、均勻交配、高斯突變） |
| `train.py` | 訓練腳本（支援 Pygame 即時視覺化與 `--headless` 高速訓練） |
| `play.py` | 載入 `best_genome.json` 觀看 AI 闖關，或以 `--human` 手動遊玩 |
| `neuroevolution_paper.pdf` | 完整專題小論文（含摘要、介紹、方法與資料、結果圖表、討論） |
| `pyproject.toml` | 專案與套件相依設定（`numpy`, `pygame`） |

---

## 🚀 快速開始（使用 `uv` 建立 `.venv`）

```powershell
# 1. 建立並啟用虛擬環境
uv venv --python 3.11 .venv
uv pip install numpy pygame

# 2. 開啟 Pygame 即時視覺化訓練（按 Space 切換倍速，S 儲存最佳基因）
.venv\Scripts\python.exe train.py

# 3. 快速無頭訓練（60 世代、族群大小 80）
.venv\Scripts\python.exe train.py --headless --generations 60 --pop-size 80

# 4. 觀看訓練好的 AI 實際遊玩
.venv\Scripts\python.exe play.py

# 5. 手動遊玩 Python 版（方向鍵 / WASD + 空白鍵）
.venv\Scripts\python.exe play.py --human
```

---

## 📊 實驗結果摘要（60 世代無頭訓練）

- **訓練耗時**：17 秒（族群大小 80）
- **演化里程碑**：
  - **Gen 1**：突破第 1 關（Best Fitness `1901.4`、Avg `181.8`）
  - **Gen 11**：突破第 2 關全部隱藏尖刺，進入第 3 關（Best Fitness `3135.3`）
  - **Gen 59**：達到歷史最高適應度 `3169.5`、最高平均適應度 `1631.2`
- **回放驗證**：載入 `best_genome.json` 可於 434 步內穩定通過前 2 關並推進至第 3 關。

---

## 📄 授權條款

MIT License（原遊戲概念來自 [dont-trust-the-floor](https://github.com/chmy1985012/dont-trust-the-floor)）
