# LeaseCheck 租約檢查器

貼上租約條文，和內政部「住宅租賃定型化契約應記載及不得記載事項」（民國 114 年 4 月 18 日修正）逐條比對。

- 紅色方塊：可能違規　黃色三角形：請你核對　綠色圓形：符合規定　灰色半圓：規定沒有提到，不判斷
- 點結果上方的色塊，可以只看那一種；有紅燈時會產生可以傳給房東的訊息
- 結果只供參考，不是法律意見

## 安裝與啟動

需要 Python 3.13 左右的版本（實際使用 3.13.5），建議有 NVIDIA 顯示卡。

```
pip install -r requirements.txt
python -X utf8 app.py
```

在 Windows 上，`pip` 預設裝的是 CPU 版 PyTorch。要用顯示卡，請先照 [PyTorch 官網](https://pytorch.org/get-started/locally/) 的指令安裝 CUDA 版。

第一次執行會下載約 3.5 GB 的模型。載入完成後，打開 http://127.0.0.1:7861 。

也可以直接由上往下執行 `LeaseCheck.ipynb`。

## 運作方式

1. 把 31 點規定切成 55 塊，用 `intfloat/multilingual-e5-small` 轉成向量
2. 每條租約條文用 NumPy 找出最接近的 2 塊規定
3. `Qwen/Qwen2.5-1.5B-Instruct` 用兩種問法各判斷一次
4. 兩種都說違規是紅燈；只有一種說違規是黃燈，請人核對

## 檔案

| 檔案 | 內容 |
|---|---|
| `LeaseCheck_Slides.pdf` | 英文簡報，12 頁 |
| `LeaseCheck.ipynb` | 完整 notebook，由上往下執行 |
| `leasecheck.py` | 檢索與判斷 |
| `app.py` | 操作介面 |
| `evaluate.py` | 測試程式：`tune`、`test`、`int4`、`speed` |
| `data/` | 規定、測試條款、範例租約 |
| `requirements.txt` | 需要的套件 |
| `results/` | 測試結果；`round1`、`round2` 是前兩輪的紀錄 |

## 主要結果（60 條全新條款，只測一次）

- 24 條違規條款，23 條亮紅燈或黃燈；沒有違規條款被標成綠燈
- 18 條規定沒提到的條款，全部不判斷
- 紅燈 14 條中 11 條為真；另有 15 條黃燈需要人工核對
- 23 條警示中，8 條附的規定不是正確依據

測試條款與標籤由 Claude 協助撰寫，尚未經律師複核。沒有在 Colab 或只有 CPU 的電腦上測試過。
