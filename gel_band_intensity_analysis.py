"""
アガロースゲル電気泳動画像からPCR産物のバンド強度を半定量解析するスクリプト。

各レーンの目的バンドROIと背景ROIをマウスで選択し、Integrated Densityを計算します。
1 ng/reactionの3反復平均を100%として、希釈系列の相対バンド強度を出力します。
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================
# ユーザー設定
# =========================

# 解析するゲル画像のパス。
# Windowsパスは、下の例のように / 区切りで書くと unicodeescape エラーを避けられます。
IMAGE_PATH = Path(
    "C:/Users/risa4/OneDrive/ドキュメント/Office のカスタム テンプレート/"
    "デスクトップ/植物病理/電気泳動結果/260620_0002.tif"
)

# 出力先フォルダ。画像と同じフォルダ内の「解析結果」フォルダに保存します。
OUTPUT_DIR = IMAGE_PATH.parent / "解析結果"

# 暗い背景に明るいバンドなら False。
# 明るい背景に暗いバンドなら True にして、バンドが明るくなるように反転します。
INVERT_IMAGE = False

# ROI選択画面の表示倍率。1.0 = 等倍、0.5 = 半分。
# さらに下の最大表示サイズに収まるよう、自動で小さくします。
DISPLAY_SCALE = 1.0
MAX_DISPLAY_WIDTH = 1200
MAX_DISPLAY_HEIGHT = 800

# 検出判定しきい値。
# corrected_intensity > negative_control_intensity * DETECTION_FOLD_OVER_NEGATIVE
#                     + DETECTION_EXTRA_MARGIN
# の場合に detected=True とします。
# 初期設定では「Negative controlより大きければTrue」です。
DETECTION_FOLD_OVER_NEGATIVE = 1.0
DETECTION_EXTRA_MARGIN = 0.0

# 微小な正の値を「検出あり」としすぎないための最低相対強度。
# 例: 5.0なら、1 ng基準の5%未満は detected=False にします。
MIN_RELATIVE_INTENSITY_FOR_DETECTION = 10.0

# 背景補正の方法。
# Trueにすると、背景ROIを手で選ばず、バンドROIの上下から自動で背景を推定します。
AUTO_BACKGROUND_FROM_BAND_ROI = False

# Trueにすると、解析開始時に背景ROIを1〜2か所だけ選び、
# その共通背景値を全レーンの補正に使います。
USE_COMMON_BACKGROUND_ROIS = True
COMMON_BACKGROUND_ROI_COUNT = 2

# 自動背景ROIの設定。
# バンドROIのすぐ上下を避ける余白と、背景として使う帯の高さです。
BACKGROUND_MARGIN_PIXELS = 18
BACKGROUND_STRIP_HEIGHT_PIXELS = 30

# "mean" または "median"。ImageJの例に寄せたい場合は "median" も使えます。
BACKGROUND_STATISTIC = "median"

# バンドが出なかった、泳動が乱れた、ピペットミスなどで無効にするレーン番号。
# ここに入れたレーンはROI選択・濃度別平均・1 ng基準平均から除外します。
INVALID_LANE_NUMBERS = []

# Trueにすると、最初に選んだバンドROI/背景ROIのサイズを全レーンで固定します。
# 以後はドラッグした四角の「中心」だけを使い、幅と高さは初回ROIにそろえます。
USE_FIXED_ROI_SIZE = True

PLOT_FILENAME = "band_intensity_plot.png"
ROI_DEBUG_FILENAME = "roi_debug_overlay.png"

LAST_BAND_ROI_FOR_AUTO_BACKGROUND = None
AUTO_BACKGROUND_PENDING = False
LAST_AUTO_BACKGROUND_MEAN = None
ORIGINAL_GRAY_IMAGE = None
COMMON_BACKGROUND_PENDING = False
COMMON_BACKGROUND_MEAN = None
COMMON_BACKGROUND_ROIS = []


# =========================
# 固定レーン構成
# =========================

LANES = [
    {
        "lane_number": 1,
        "lane_name": "Marker",
        "dna_amount_ng_per_reaction": np.nan,
        "replicate": np.nan,
        "analyze": False,
        "include_in_summary": False,
    },
    {
        "lane_number": 2,
        "lane_name": "Negative control",
        "dna_amount_ng_per_reaction": 0.0,
        "replicate": np.nan,
        "analyze": True,
        "include_in_summary": False,
    },
]

for dna_amount in [1.0, 0.1, 0.01, 0.001, 0.0001]:
    for replicate in [1, 2, 3]:
        LANES.append(
            {
                "lane_number": len(LANES) + 1,
                "lane_name": f"{dna_amount:g} ng/reaction replicate {replicate}",
                "dna_amount_ng_per_reaction": dna_amount,
                "replicate": replicate,
                "analyze": True,
                "include_in_summary": True,
            }
        )

for lane in LANES:
    if lane["lane_number"] in INVALID_LANE_NUMBERS:
        lane["analyze"] = False
        lane["include_in_summary"] = False
        lane["lane_name"] = f"{lane['lane_name']} (invalid)"


def load_grayscale_image(image_path: Path | str, invert: bool = False) -> np.ndarray:
    """画像を読み込み、グレースケール化し、必要に応じて白黒反転します。"""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(
            f"画像ファイルが見つかりません: {path}\n"
            "コード上部の IMAGE_PATH を実際のゲル画像ファイルに変更してください。"
        )

    # cv2.imreadはWindowsの日本語パスで失敗することがあるため、np.fromfileで読み込みます。
    image_bytes = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            f"画像を読み込めませんでした: {path}\n"
            "TIFF形式が特殊な場合は、ImageJやペイント等でPNGに変換してから試してください。"
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if invert:
        gray = cv2.bitwise_not(gray)
    return gray


def prepare_display_image(gray: np.ndarray, display_scale: float) -> tuple[np.ndarray, float]:
    """ROI選択用に画像サイズを調整し、実際の表示倍率を返します。"""
    if display_scale <= 0:
        raise ValueError("DISPLAY_SCALE は0より大きい値にしてください。")

    height, width = gray.shape[:2]
    fit_scale = min(MAX_DISPLAY_WIDTH / width, MAX_DISPLAY_HEIGHT / height, 1.0)
    actual_scale = min(display_scale, fit_scale)

    if actual_scale == 1.0:
        return gray.copy(), actual_scale

    new_width = max(1, int(width * actual_scale))
    new_height = max(1, int(height * actual_scale))
    display_image = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)
    print(
        f"ROI選択用に画像を {actual_scale:.3f} 倍へ縮小表示します "
        f"({width}x{height} -> {new_width}x{new_height})。"
    )
    return display_image, actual_scale


def select_roi_for_lane(
    display_image: np.ndarray,
    display_scale: float,
    lane: dict,
    roi_type: str,
    fixed_size: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """OpenCVのGUIでROIを選択し、元画像スケールの座標に戻します。"""
    global AUTO_BACKGROUND_PENDING
    global LAST_AUTO_BACKGROUND_MEAN
    global LAST_BAND_ROI_FOR_AUTO_BACKGROUND
    global COMMON_BACKGROUND_PENDING

    if USE_COMMON_BACKGROUND_ROIS and COMMON_BACKGROUND_PENDING:
        COMMON_BACKGROUND_PENDING = False
        if not COMMON_BACKGROUND_ROIS:
            raise ValueError("共通背景ROIが見つかりません。")
        print(f"Lane {lane['lane_number']}: 背景ROIは共通背景を使用します。")
        return COMMON_BACKGROUND_ROIS[0]

    if AUTO_BACKGROUND_FROM_BAND_ROI and AUTO_BACKGROUND_PENDING:
        if LAST_BAND_ROI_FOR_AUTO_BACKGROUND is None:
            raise ValueError("自動背景計算用のバンドROIが見つかりません。")
        background_mean, top_roi, bottom_roi = calculate_auto_background_mean(
            ORIGINAL_GRAY_IMAGE, LAST_BAND_ROI_FOR_AUTO_BACKGROUND
        )
        LAST_AUTO_BACKGROUND_MEAN = background_mean
        AUTO_BACKGROUND_PENDING = False
        auto_roi = bottom_roi or top_roi
        if auto_roi is None:
            raise ValueError("自動背景ROIが作れませんでした。")
        print(f"Lane {lane['lane_number']}: 背景ROIはバンド下側から自動推定しました。")
        return auto_roi

    title = f"Lane {lane['lane_number']} {lane['lane_name']} - {roi_type}"
    print("\n----------------------------------------")
    print(f"Lane {lane['lane_number']}: {lane['lane_name']}")
    print(f"{roi_type} をマウスでドラッグして選択してください。")
    if fixed_size is not None:
        print(f"ROIサイズ固定モード: 幅 {fixed_size[0]} px、高さ {fixed_size[1]} px にそろえます。")
        print("ドラッグした四角の中心位置だけを使います。")
    print("選択後: Enter または Space で確定")
    print("やり直し/キャンセル: Esc または c")

    x, y, w, h = cv2.selectROI(title, display_image, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)

    if w == 0 or h == 0:
        raise RuntimeError(
            f"Lane {lane['lane_number']} ({lane['lane_name']}) の {roi_type} が選択されませんでした。"
        )

    original_x = int(round(x / display_scale))
    original_y = int(round(y / display_scale))
    if fixed_size is None:
        original_w = int(round(w / display_scale))
        original_h = int(round(h / display_scale))
    else:
        original_w, original_h = fixed_size
        center_x = int(round((x + w / 2) / display_scale))
        center_y = int(round((y + h / 2) / display_scale))
        original_x = center_x - original_w // 2
        original_y = center_y - original_h // 2

    selected_roi = original_x, original_y, original_w, original_h
    if USE_COMMON_BACKGROUND_ROIS:
        COMMON_BACKGROUND_PENDING = True

    if AUTO_BACKGROUND_FROM_BAND_ROI:
        LAST_BAND_ROI_FOR_AUTO_BACKGROUND = selected_roi
        AUTO_BACKGROUND_PENDING = True

    return selected_roi


def calculate_roi_values(gray: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[float, int]:
    """ROI内のIntegrated Densityと面積を計算します。"""
    x, y, w, h = roi
    roi_pixels = gray[y : y + h, x : x + w]
    integrated_density = float(np.sum(roi_pixels))
    area = int(w * h)
    return integrated_density, area


def calculate_background_mean(gray: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    if USE_COMMON_BACKGROUND_ROIS and COMMON_BACKGROUND_MEAN is not None:
        return float(COMMON_BACKGROUND_MEAN)

    global LAST_AUTO_BACKGROUND_MEAN
    if AUTO_BACKGROUND_FROM_BAND_ROI and LAST_AUTO_BACKGROUND_MEAN is not None:
        background_mean = LAST_AUTO_BACKGROUND_MEAN
        LAST_AUTO_BACKGROUND_MEAN = None
        return float(background_mean)

    """背景ROIの平均ピクセル強度を計算します。"""
    x, y, w, h = roi
    roi_pixels = gray[y : y + h, x : x + w]
    return float(np.mean(roi_pixels))


def clip_roi_to_image(
    roi: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """ROIが画像外にはみ出した場合、画像内に収まるように切り詰めます。"""
    x, y, w, h = roi
    image_height, image_width = image_shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + w)
    y2 = min(image_height, y + h)

    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0 or clipped_h <= 0:
        return None
    return x1, y1, clipped_w, clipped_h


def calculate_auto_background_mean(
    gray: np.ndarray,
    band_roi: tuple[int, int, int, int],
) -> tuple[float, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """バンドROIの上下にある細い領域から背景強度を自動推定します。"""
    x, y, w, h = band_roi
    margin = BACKGROUND_MARGIN_PIXELS
    strip_h = BACKGROUND_STRIP_HEIGHT_PIXELS

    top_roi = None
    bottom_roi = clip_roi_to_image((x, y + h + margin, w, strip_h), gray.shape)

    background_pixels = []
    for roi in [top_roi, bottom_roi]:
        if roi is None:
            continue
        rx, ry, rw, rh = roi
        background_pixels.append(gray[ry : ry + rh, rx : rx + rw].reshape(-1))

    if not background_pixels:
        raise ValueError("自動背景ROIが画像内に作れませんでした。バンドROIの位置を確認してください。")

    pixels = np.concatenate(background_pixels)
    if BACKGROUND_STATISTIC == "median":
        background_value = float(np.median(pixels))
    elif BACKGROUND_STATISTIC == "mean":
        background_value = float(np.mean(pixels))
    else:
        raise ValueError('BACKGROUND_STATISTIC は "mean" または "median" にしてください。')

    return background_value, top_roi, bottom_roi


def select_common_background_rois(
    gray: np.ndarray,
    display_image: np.ndarray,
    display_scale: float,
    roi_count: int,
) -> tuple[float, list[tuple[int, int, int, int]]]:
    """解析全体で共通して使う背景ROIを選択し、背景値を計算します。"""
    rois = []
    pixels_list = []

    print("\n共通背景ROIを選択します。")
    print("バンド、スメア、白っぽいムラ、暗すぎる端を避けた背景部分を選んでください。")
    print("ここで選んだ背景値を、全レーンの背景補正に共通で使います。")

    for i in range(roi_count):
        title = f"Common background ROI {i + 1}/{roi_count}"
        print(f"\n共通背景ROI {i + 1}/{roi_count} を選択してください。")
        print("選択後: Enter または Space で確定")

        x, y, w, h = cv2.selectROI(title, display_image, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(title)

        if w == 0 or h == 0:
            raise RuntimeError("共通背景ROIが選択されませんでした。")

        roi = (
            int(round(x / display_scale)),
            int(round(y / display_scale)),
            int(round(w / display_scale)),
            int(round(h / display_scale)),
        )
        rois.append(roi)

        rx, ry, rw, rh = roi
        pixels_list.append(gray[ry : ry + rh, rx : rx + rw].reshape(-1))

    pixels = np.concatenate(pixels_list)
    if BACKGROUND_STATISTIC == "median":
        background_value = float(np.median(pixels))
    elif BACKGROUND_STATISTIC == "mean":
        background_value = float(np.mean(pixels))
    else:
        raise ValueError('BACKGROUND_STATISTIC は "mean" または "median" にしてください。')

    print(f"\n共通背景値 = {background_value:.3f}")
    return background_value, rois


def analyze_lanes(gray: np.ndarray) -> pd.DataFrame:
    """各レーンのROIを選択し、背景補正後のバンド強度を計算します。"""
    global ORIGINAL_GRAY_IMAGE
    global COMMON_BACKGROUND_MEAN
    global COMMON_BACKGROUND_ROIS
    ORIGINAL_GRAY_IMAGE = gray

    display_image, actual_display_scale = prepare_display_image(gray, DISPLAY_SCALE)
    rows = []
    fixed_band_size = None
    fixed_background_size = None
    common_background_mean = None
    common_background_rois = []

    if USE_COMMON_BACKGROUND_ROIS:
        common_background_mean, common_background_rois = select_common_background_rois(
            gray,
            display_image,
            actual_display_scale,
            COMMON_BACKGROUND_ROI_COUNT,
        )
        COMMON_BACKGROUND_MEAN = common_background_mean
        COMMON_BACKGROUND_ROIS = common_background_rois

    print("\nROI選択を開始します。")
    print("Markerはバンド強度解析から除外します。")
    print("各解析対象レーンについて、目的バンドROI、背景ROIの順に選択してください。")
    print("背景ROIは、同じレーン近傍でバンドを含まない領域を選ぶと補正が安定します。")

    for lane in LANES:
        if not lane["analyze"]:
            print(f"\nLane {lane['lane_number']}: {lane['lane_name']} は解析から除外します。")
            continue

        band_roi = select_roi_for_lane(
            display_image,
            actual_display_scale,
            lane,
            "目的バンドROI",
            fixed_size=fixed_band_size if USE_FIXED_ROI_SIZE else None,
        )
        if USE_FIXED_ROI_SIZE and fixed_band_size is None:
            fixed_band_size = (band_roi[2], band_roi[3])

        background_roi = select_roi_for_lane(
            display_image,
            actual_display_scale,
            lane,
            "背景ROI",
            fixed_size=fixed_background_size if USE_FIXED_ROI_SIZE else None,
        )
        if USE_FIXED_ROI_SIZE and fixed_background_size is None:
            fixed_background_size = (background_roi[2], background_roi[3])

        raw_integrated_density, band_area = calculate_roi_values(gray, band_roi)
        background_mean = calculate_background_mean(gray, background_roi)
        corrected_intensity = raw_integrated_density - background_mean * band_area

        rows.append(
            {
                "lane_number": lane["lane_number"],
                "lane_name": lane["lane_name"],
                "dna_amount_ng_per_reaction": lane["dna_amount_ng_per_reaction"],
                "replicate": lane["replicate"],
                "raw_integrated_density": raw_integrated_density,
                "background_mean": background_mean,
                "background_corrected_intensity": corrected_intensity,
                "include_in_summary": lane["include_in_summary"],
                "band_roi_x": band_roi[0],
                "band_roi_y": band_roi[1],
                "band_roi_w": band_roi[2],
                "band_roi_h": band_roi[3],
                "background_roi_x": background_roi[0],
                "background_roi_y": background_roi[1],
                "background_roi_w": background_roi[2],
                "background_roi_h": background_roi[3],
            }
        )

    return pd.DataFrame(rows)


def add_relative_intensity_and_detection(results: pd.DataFrame) -> pd.DataFrame:
    """1 ng/reactionの3反復平均を100%として相対強度と検出判定を追加します。"""
    reference_mask = results["include_in_summary"] & np.isclose(
        results["dna_amount_ng_per_reaction"], 1.0
    )
    reference_mean = results.loc[reference_mask, "background_corrected_intensity"].mean()

    if pd.isna(reference_mean) or reference_mean == 0:
        raise ValueError("1 ng/reactionの参照平均が0またはNaNです。ROI選択や画像反転設定を確認してください。")

    negative_mask = results["lane_name"].eq("Negative control")
    if not negative_mask.any():
        raise ValueError("Negative controlの結果が見つかりません。")

    negative_control_intensity = float(
        results.loc[negative_mask, "background_corrected_intensity"].iloc[0]
    )
    detection_threshold = (
        negative_control_intensity * DETECTION_FOLD_OVER_NEGATIVE + DETECTION_EXTRA_MARGIN
    )

    results = results.copy()
    results["relative_intensity_percent"] = (
        results["background_corrected_intensity"] / reference_mean * 100.0
    )
    results["detected"] = (
        (results["background_corrected_intensity"] > detection_threshold)
        & (results["relative_intensity_percent"] >= MIN_RELATIVE_INTENSITY_FOR_DETECTION)
    )

    print("\n計算に使用した基準値:")
    print(f"1 ng/reaction 3反復の平均補正強度 = {reference_mean:.3f}")
    print(f"Negative control 補正強度 = {negative_control_intensity:.3f}")
    print(f"検出判定しきい値 = {detection_threshold:.3f}")
    print(f"最低相対強度しきい値 = {MIN_RELATIVE_INTENSITY_FOR_DETECTION:.3f}%")

    negative_corrected = results.loc[
        results["include_in_summary"] & (results["background_corrected_intensity"] < 0)
    ]
    if not negative_corrected.empty:
        print("\n注意: 背景補正後強度がマイナスのレーンがあります。")
        print("バンドROIが目的バンドからずれている、背景ROIが明るすぎる、または白黒反転設定が逆の可能性があります。")
        print(negative_corrected[["lane_number", "lane_name", "background_corrected_intensity"]])

    return results


def summarize_by_concentration(results: pd.DataFrame) -> pd.DataFrame:
    """Negative controlを除外し、DNA量ごとに平均値・標準偏差・検出数を集計します。"""
    target_results = results[results["include_in_summary"]].copy()
    summary = (
        target_results.groupby("dna_amount_ng_per_reaction", as_index=False)
        .agg(
            mean_relative_intensity_percent=("relative_intensity_percent", "mean"),
            sd_relative_intensity_percent=("relative_intensity_percent", "std"),
            detected_count=("detected", "sum"),
            total_replicates=("detected", "count"),
        )
        .sort_values("dna_amount_ng_per_reaction", ascending=False)
    )
    return summary


def save_plot(summary: pd.DataFrame, output_path: Path) -> None:
    """DNA量に対する相対バンド強度の平均値を、標準偏差つきでプロットします。"""
    plot_data = summary.sort_values("dna_amount_ng_per_reaction")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(
        plot_data["dna_amount_ng_per_reaction"],
        plot_data["mean_relative_intensity_percent"],
        yerr=plot_data["sd_relative_intensity_percent"].fillna(0),
        fmt="o-",
        capsize=5,
        linewidth=1.8,
        markersize=6,
    )

    for _, row in plot_data.iterrows():
        x = row["dna_amount_ng_per_reaction"]
        y = row["mean_relative_intensity_percent"]
        detected_count = int(row["detected_count"])
        total_replicates = int(row["total_replicates"])
        label = f"detected {detected_count}/{total_replicates}"
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xscale("log")
    ax.set_xlabel("DNA amount (ng/reaction)")
    ax.set_ylabel("Relative band intensity (%)")
    ax.set_title("Semi-quantitative PCR band intensity")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_roi_debug_overlay(gray: np.ndarray, results: pd.DataFrame, output_path: Path) -> None:
    """選択したROIを確認するための画像を保存します。"""
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for _, row in results.iterrows():
        lane_number = int(row["lane_number"])

        bx = int(row["band_roi_x"])
        by = int(row["band_roi_y"])
        bw = int(row["band_roi_w"])
        bh = int(row["band_roi_h"])
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
        cv2.putText(
            overlay,
            f"L{lane_number} band",
            (bx, max(15, by - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

        gx = int(row["background_roi_x"])
        gy = int(row["background_roi_y"])
        gw = int(row["background_roi_w"])
        gh = int(row["background_roi_h"])
        cv2.rectangle(overlay, (gx, gy), (gx + gw, gy + gh), (255, 255, 0), 2)
        cv2.putText(
            overlay,
            f"L{lane_number} bg",
            (gx, max(15, gy - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # 日本語パスでも保存しやすいように imencode + tofile を使います。
    success, encoded = cv2.imencode(".png", overlay)
    if not success:
        raise ValueError("ROI確認画像の作成に失敗しました。")
    encoded.tofile(str(output_path))


def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    gray = load_grayscale_image(IMAGE_PATH, invert=INVERT_IMAGE)
    results = analyze_lanes(gray)
    results = add_relative_intensity_and_detection(results)
    summary = summarize_by_concentration(results)

    lane_output = output_dir / "band_intensity_results_by_lane.csv"
    summary_output = output_dir / "band_intensity_summary_by_concentration.csv"
    plot_output = output_dir / PLOT_FILENAME
    roi_debug_output = output_dir / ROI_DEBUG_FILENAME

    lane_columns = [
        "lane_number",
        "lane_name",
        "dna_amount_ng_per_reaction",
        "replicate",
        "raw_integrated_density",
        "background_mean",
        "background_corrected_intensity",
        "relative_intensity_percent",
        "detected",
    ]
    results[lane_columns].to_csv(lane_output, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_output, index=False, encoding="utf-8-sig")
    save_plot(summary, plot_output)
    save_roi_debug_overlay(gray, results, roi_debug_output)

    print("\n解析が完了しました。")
    print(f"出力1: {lane_output}")
    print(f"出力2: {summary_output}")
    print(f"出力3: {plot_output}")
    print(f"ROI確認画像: {roi_debug_output}")


if __name__ == "__main__":
    main()
