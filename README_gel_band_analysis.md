# アガロースゲルPCRバンド強度 半定量解析

## 1. VSCodeで開く

1. VSCodeで `C:\Users\risa4` フォルダを開きます。
2. `gel_band_intensity_analysis.py` を開きます。
3. Python拡張機能が入っていない場合は、VSCodeの案内に従ってインストールします。

## 2. ライブラリをインストール

VSCodeのターミナルで以下を実行します。

```powershell
pip install -r requirements_gel_band_analysis.txt
```

`pip` が見つからない場合は、VSCode右下のPython interpreterを選択してから、次のどちらかを試してください。

```powershell
python -m pip install -r requirements_gel_band_analysis.txt
```

```powershell
py -m pip install -r requirements_gel_band_analysis.txt
```

## 3. 画像パスを設定

`gel_band_intensity_analysis.py` の上部にある `IMAGE_PATH` を、実際のゲル画像に変更します。

```python
IMAGE_PATH = r"C:\path\to\your\gel_image.png"
```

明るい背景に暗いバンドの画像では、次の設定を `True` にしてください。

```python
INVERT_IMAGE = True
```

## 4. 実行

VSCodeのターミナルで以下を実行します。

```powershell
python gel_band_intensity_analysis.py
```

または、VSCode右上の実行ボタンから実行できます。

## 5. ROI選択

Markerは自動的に解析から除外されます。

各解析対象レーンについて、以下の順番でROIを選択してください。

1. 目的バンドROI
2. 背景ROI

ROI選択画面の操作:

- マウスでドラッグ: ROI選択
- Enter または Space: 確定
- Esc または c: キャンセル

## 6. 出力

同じフォルダに以下が保存されます。

- `band_intensity_results_by_lane.csv`
- `band_intensity_summary_by_concentration.csv`
- `band_intensity_plot.png`

この解析は従来PCRゲル画像の半定量解析です。qPCRのCq値のような厳密な定量ではなく、希釈系列における相対的なバンド強度と検出限界の確認を目的としています。
