# ミニバッチSGD可視化教材 — 開発者向け設計書

---

## 1. 概要

2次元パラメータ空間でのミニバッチSGDと全データGDの最適化軌跡を比較する教材。
単一HTMLファイル（HTML + Canvas 2D + Vanilla JS）で動作し、外部依存なし。

**教育目的**: ミニバッチ勾配の分散（∝ 1/バッチサイズ）が局所最適脱出の鍵であることを視覚的に示す。

---

## 2. ファイル構成

```
minibatch_sgd_viz.html
├── <style>       CSS（ダークテーマ、3パネルレイアウト）
├── <body>        UIレイアウト（Canvas ×3、スライダー、ボタン）
└── <script>
    ├── 設定定数
    ├── ユーティリティ（乱数、座標変換、シャッフル）
    ├── データ生成（makeData）
    ├── 損失・勾配計算（lossAt, gradAt）
    ├── グリッド生成（makeGrid）
    ├── 描画関数（drawHeatmap, drawData, renderLoss, renderTraj）
    ├── 状態更新（updateStats, updateExpl）
    ├── 最適化ループ（doStep）
    └── イベントハンドラ・初期化
```

---

## 3. 数理モデル

### 3.1 データ生成

2クラスタのガウス分布から合計30点を生成する。

| クラスタ | 中心 | 点数 | 役割 |
|---------|------|------|------|
| A | (−1.0, −0.3) | 20点 | 大域最適 |
| B | (1.0, 0.3) | 10点 | 局所最適 |

各点: $d_i \sim \mathcal{N}(\mu_c, 0.32^2 I)$

### 3.2 損失関数

$$L(\theta, \mathcal{D}) = \frac{1}{|\mathcal{D}|} \sum_{i \in \mathcal{D}} L_i(\theta) + L_\text{bar}(\theta)$$

**データ項（負のガウスカーネル）:**

$$L_i(\theta) = -\exp\!\left(-\frac{\|\theta - d_i\|^2}{2\sigma^2}\right), \quad \sigma = 0.8$$

θ がデータ点に近いほど損失が低い。勾配降下でθがデータ点に引き寄せられる。

**バリア項（ガウス型の損失の山）:**

$$L_\text{bar}(\theta) = \lambda \cdot \exp\!\left(-\frac{\|\theta - c\|^2}{2\sigma_b^2}\right)$$

| パラメータ | 値 | 意味 |
|-----------|-----|------|
| $c$ | (0, 0) | バリア中心（クラスタ間） |
| $\sigma_b$ | 0.50 | バリアの広がり |
| $\lambda$ | 0.16 | バリア強度 |

### 3.3 勾配

**データ項の勾配（ミニバッチ $B$ に対して）:**

$$\nabla_\theta L_\text{data} = \frac{1}{|B|} \sum_{i \in B} \exp\!\left(-\frac{\|\theta-d_i\|^2}{2\sigma^2}\right) \cdot \frac{\theta - d_i}{\sigma^2}$$

**バリア項の勾配:**

$$\nabla_\theta L_\text{bar} = -\lambda \exp\!\left(-\frac{\|\theta-c\|^2}{2\sigma_b^2}\right) \cdot \frac{\theta - c}{\sigma_b^2}$$

**ミニバッチSGDの実効勾配（ノイズ付き）:**

$$\hat{g} = \nabla_\theta L_\text{data} + \nabla_\theta L_\text{bar} + \varepsilon, \quad \varepsilon \sim \mathcal{N}\!\left(0,\, \frac{\tau^2}{|B|} I\right)$$

$\tau = 0.50$（`NOISE_SCALE`）。全データGD（$|B|=30$）はノイズなし（確定的）。

### 3.4 パラメータ更新

$$\theta \leftarrow \theta - \eta \cdot \hat{g}$$

---

## 4. バリア強度のキャリブレーション

バリア強度 $\lambda=0.16$ はクラスタB中心 $(1.0, 0.3)$ で全データGDの勾配をほぼ相殺するよう設計している。

**B中心での全データデータ勾配（x成分）:**

$$g_x^\text{data} = \frac{20}{30} \cdot \underbrace{0.1038}_{A\text{点1個あたり}} = 0.0692$$

**B中心でのバリア勾配（x成分）:**

$$|g_x^\text{bar}| = 0.16 \times \underbrace{e^{-1.09/0.5}}_{=0.113} \times \frac{1.0}{0.25} = 0.0723$$

**全データGDの正味勾配:** $0.0692 - 0.0723 = -0.0031$（B方向、実質停止）

**ミニバッチ（A点のみ6点）の正味勾配:** $0.1038 - 0.0723 = +0.0315$（A方向に移動可能）

---

## 5. ノイズ設計と脱出確率

ノイズなしでは $\mathbb{E}[\hat{g}_\text{batch}] = g_\text{full}$ であるため、バリアで全データGDが停止する条件では SGD の期待移動量も負（B方向）になる。脱出は勾配ノイズの確率的揺らぎによってのみ実現する。

**1次元近似（x方向）での脱出確率:**  
B中心から障壁（原点）まで距離 $d \approx 1.0$、ドリフト $\mu \approx -0.00077$/step（B方向）、ノイズ標準偏差 $\sigma_s = \eta \cdot \tau / \sqrt{|B|}$ とすると、1000ステップでの脱出確率は反射原理より:

$$P(\text{脱出} \mid T=1000) \approx 2\,\Phi\!\left(-\frac{d}{\sigma_s \sqrt{T}}\right)$$

| バッチサイズ | $\sigma_s$ | 脱出確率（目安） |
|:-----------:|:----------:|:--------------:|
| 2 | 0.088 | ~72% |
| 4 | 0.063 | ~61% |
| 6 | 0.051 | ~53% |
| 30（GD） | 0（ノイズなし） | ≈ 0% |

全データGD（$|B|=30$）にはノイズを付与しないため、確定的にB付近に留まる。

---

## 6. 座標系

| 変数 | 範囲 | 説明 |
|------|------|------|
| パラメータ空間 | $[-2.6, 2.6]^2$ | θ の探索範囲 |
| キャンバス | $268 \times 268$ px | 各パネル |
| y軸 | 上下反転 | キャンバスの原点は左上のため |

変換関数:
```javascript
const px = v => (v - PMIN) / (PMAX - PMIN) * CW;        // θ₁ → canvas x
const py = v => CH - (v - PMIN) / (PMAX - PMIN) * CH;   // θ₂ → canvas y（反転）
```

---

## 7. レンダリングパイプライン

```
doStep()
  ├── gradAt(tSGD, batch)   → tSGD を更新、pathSGD に追記
  ├── gradAt(tGD, allData)  → tGD  を更新、pathGD  に追記
  ├── sampleBatch()         → 次のミニバッチをサンプリング
  ├── makeGrid(batch)       → ② 用グリッドを再計算
  └── renderAll()
        ├── renderData()    → ① キャンバス（データ点 + ミニバッチ強調）
        ├── renderLoss()    → ② キャンバス（ミニバッチ損失ヒートマップ + 勾配矢印）
        ├── renderTraj()    → ③ キャンバス（全データ損失ヒートマップ + 2軌跡）
        ├── updateStats()   → ステータスバー（ステップ数、θ 値、損失）
        └── updateExpl()    → 解説テキスト（バッチ組成、脱出判定）
```

---

## 8. 状態変数

| 変数 | 型 | 説明 |
|------|----|------|
| `allData` | `{x, y, g}[]` | 全データ点（g='A' or 'B'） |
| `batch` | `{x, y, g}[]` | 現在のミニバッチ |
| `tSGD` | `[number, number]` | SGD の現在 θ |
| `tGD` | `[number, number]` | GD の現在 θ |
| `pathSGD` | `[number,number][]` | SGD の軌跡履歴 |
| `pathGD` | `[number,number][]` | GD の軌跡履歴 |
| `fGrid` | `number[][]` | 全データ損失グリッド（③用、固定） |
| `bGrid` | `number[][]` | ミニバッチ損失グリッド（②用、毎ステップ更新） |
| `stepN` | `number` | 現在のステップ数 |

### 初期化の分離

データ生成（`initData`）と最適化リセット（`resetOptim`）を分離している。  
リセットボタンは `resetOptim` のみ呼ぶため、`fGrid`（全データ損失面）はリセット後も変化しない。

```javascript
const initData  = () => { makeData(); fGrid = makeGrid(allData); };
const resetOptim = () => { tSGD = [...INIT]; tGD = [...INIT]; /* ... */ };
const init = () => { initData(); resetOptim(); };
```

---

## 9. ミニバッチサンプリング

Fisher-Yates シャッフルを用いた非復元抽出（`sampleBatch`）。

```javascript
const shuffled = arr => { /* Fisher-Yates */ };
const sampleBatch = () => shuffled(allData).slice(0, getBs());
```

---

## 10. カラーマップ

5色のキーカラーを線形補間する独自実装。

```
0.00: 青  (0, 80, 220)   — 低損失
0.25: シアン (0, 200, 160)
0.50: 緑  (40, 210, 40)
0.75: 黄  (220, 200, 0)
1.00: 赤  (220, 30, 30)  — 高損失（バリア頂上）
```

各パネルは独自の `[lo, hi]` でノーマライズするため、パネル間での絶対値比較はできない。

---

## 11. 既知の制約と設計上のトレードオフ

### ノイズの理論的根拠と妥協点

実際のミニバッチ勾配の分散は $\text{Var}[\hat{g}] = \text{Var}[g_i] / |B|$ であり、`NOISE_SCALE`/√|B| による追加ノイズはこれを近似する。ただし30点という少ないデータ数では実際の標本分散が小さすぎるため、`NOISE_SCALE=0.50` で補正している。

### 脱出が確率的である理由

$\mathbb{E}[\hat{g}_\text{batch}] = g_\text{full}$ なので、バリアが全データGDを停止させる条件では、SGDの**期待値**もB方向への引力が勝る。脱出はノイズ項の確率的揺らぎのみに依存するため、同じ設定でも脱出する場合・しない場合が生じる。これは意図的な設計（教育的に示したい現象）。

### バッチサイズ30とのノイズの非連続性

全データGD（|B|=30）のみノイズを除外しているため、|B|=29 と |B|=30 の間に非連続がある。教育目的上「全データGD vs ミニバッチSGD」という2つの極端な例を比較する設計上の割り切り。

### ヒートマップの計算コスト

GRID=50 の場合、ステップごとに `makeGrid(batch)` が 50×50=2500回の `lossAt` 計算を行う。現状で問題ないが、GRID を大きくすると描画遅延が発生する。

---

## 12. 主要定数一覧

```javascript
const CW = 268, CH = 268;          // 各Canvasのサイズ (px)
const PMIN = -2.6, PMAX = 2.6;    // パラメータ空間の表示範囲
const SIGMA = 0.8;                 // データ損失項のバンド幅
const GRID = 50;                   // ヒートマップ解像度 (50×50)
const MAX_STEPS = 1000;            // 最大ステップ数

const CA = { x: -1.0, y: -0.3, n: 20 };   // クラスタA（大域最適）
const CB = { x:  1.0, y:  0.3, n: 10 };   // クラスタB（局所最適）
const BAR = { cx: 0.0, cy: 0.0, sigma: 0.50, lam: 0.16 }; // バリア
const INIT = [1.4, 0.6];                   // θの初期値（B付近）
const NOISE_SCALE = 0.50;                  // ミニバッチ勾配ノイズスケール
```
