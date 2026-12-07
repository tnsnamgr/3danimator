# 5頭身素体モデル（sotai5）

「下半身がむっちりとした5頭身モデル」の三面図（正面・側面・背面）をもとに作った、
ローポリの3D素体です。関節・ガイド線入りのテクスチャとボーン（スキニング）付きで、
モデルは `tools/build_sotai.py` からすべて手続き的に生成しています。

![正面・側面・背面](docs/preview.png)

![斜め4方向](docs/turnaround.png)

## ファイル

| パス | 内容 |
| --- | --- |
| `models/sotai5.glb` | 本体。メッシュ＋テクスチャ＋22ボーンのスキン入り（glTF 2.0 バイナリ） |
| `models/sotai5.obj` / `.mtl` | ボーンなしの静的メッシュ |
| `models/sotai5_base.png` | ベースカラー（明るい側の色、2048×2048） |
| `models/sotai5_shade.png` | 陰色テクスチャ（2階調トゥーン用、同じUV） |
| `viewer/index.html` | three.js のビューア（視点・投影・ポーズ・ワイヤー・ボーン表示） |
| `tools/build_sotai.py` | モデル生成スクリプト |
| `tools/preview.py` | ソフトウェア描画での確認・参考画像とのシルエット比較 |
| `tools/make_standalone.py` | ビューアとモデルを1つのHTMLにまとめる |

## 仕様

- 身長 1.50 m、5頭身（頭1つ ≒ 0.29 m）。+Y が上、+Z が正面、原点は足元の中央
- 3,136 三角形 / 2,294 頂点（UV・法線の分割後）、マテリアル1つ、UVアトラス1枚
- 胴体・腕・脚・足は一続きの閉じたメッシュ。頭・耳・胸・指は別パーツ（計16シェル）
- ボーンは Unity Humanoid と同じ名前の22本、レスト回転はすべて単位回転  
  `Hips / Spine / Chest / UpperChest / Neck / Head`、左右の
  `Shoulder / UpperArm / LowerArm / Hand / UpperLeg / LowerLeg / Foot / Toes`
- 指のボーンはありません（指は `Hand` に追従）。表情用のシェイプキーもありません

## 使い方

**Blender / Unity / Godot など**：`models/sotai5.glb` をそのまま読み込めます。
標準のPBRマテリアルだと陰影がなめらかに付くので、参考画像のようなパキッとした2階調に
したい場合は、トゥーンシェーダーの明色に `sotai5_base.png`、陰色に `sotai5_shade.png`
を割り当ててください（ビューアはこの方法で描画しています）。

**ブラウザで見る**：リポジトリのルートで

```bash
python3 -m http.server
```

を実行して `http://localhost:8000/viewer/` を開きます。サーバーなしで開ける単体HTMLが
欲しいときは次を実行すると `dist/sotai5_viewer.html` ができます。

```bash
python3 tools/make_standalone.py
```

## 作り直す・形を調整する

Python 3 と `numpy`、`Pillow` が必要です。

```bash
python3 tools/build_sotai.py
```

体型は `build_sotai.py` 冒頭の表（`LEG`、`TORSO`、`ARM`、`HEAD`、`BUST` など）で決まります。
数値は参考画像のピクセル座標（正面図の中心線からの距離・画像の行・奥行き）で書いてあるので、
画像と見比べながら直せます。確認用の画像は次で出力できます。

```bash
python3 tools/preview.py out.png --turn
```

`--ref 参考画像.png` を付けると、重ね合わせ画像とシルエットの一致度（IoU）も出力します。
`--pose walk`（`tpose`、`sit`）でスキンの変形も確認できます。

## 参考画像との違い

- 参考画像はわずかに遠近がかかっている（奥の足が見える、図ごとにあごの高さが少し違う）ため、
  三面図すべてに完全には重なりません。正面・側面・背面を合わせたシルエット一致度は IoU 0.96 です
- ひざ当ては参考画像の六角形より丸みがあります
- ふくらはぎのガイド線は、正面図と側面・背面図で高さが違うため、側面・背面寄りの位置にしています
