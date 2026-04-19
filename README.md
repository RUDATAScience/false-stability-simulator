# The Illusion of Massive Data: Social Desirability Bias Simulator

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

本リポジトリは、最大10億人（$N=10^9$）規模のモンテカルロ・シミュレーションを通じて、ビッグデータが抱える認識論的危機、すなわち**「偽の安定（False Stability）」**と**「絶対数の暴力（The Violence of Absolute Numbers）」**を数理的に証明するPythonスクリプトです。

現代のデータサイエンスが依拠する「サンプルサイズが大きければ真実に近づく（大数の法則）」という前提が、データ生成プロセスに「社会的望ましさバイアス（忖度：$v_2$）」が介在した瞬間にいかに崩壊するかを定量化し、「情報の健康診断」の必然性を提示します。

## 📌 背景と問題意識 (Background)

データ駆動型社会において、私たちは巨大なデータが示す「精密な平均値」を客観的真実だと信じています。しかし、回答者の意思決定に同調圧力や忖度が作用している場合、巨大なデータは真実を映し出すのではなく、むしろ**「歪んだ合意」を数学的な真理へとロンダリングする装置**へと変質します。

本プロジェクトのスクリプトは、以下の致命的なパラドックスを証明します。
1. **偽の安定への収束**: $N$ の極大化は標準誤差を消失させるが、その収束先は真実ではなく「バイアスに汚染された平均値」である。
2. **絶対数の暴力**: 割合（パーセンテージ）への統計的還元は、10億人中の5%、すなわち「5,000万人の悲鳴」を単なるノイズとして構造的に不可視化する。

## 🧮 数理モデル (Mathematical Model)

個人の最終的な効用 $U$ を、内発的な「本音の効用」と外発的な「忖度の効用」の線形結合として定義し、Softmax関数を通じて選択確率を算出します。

$$U_{total} = (1 - v_2)U_{true} + v_2U_{target}$$

* $v_2$: 社会的望ましさ（忖度）の重み。0で完全な本音、1で完全な社会的同調。
* $\beta$: 逆温度係数（確信度）。Softmax関数の鋭敏さを制御。
* 演算手法: 個別エージェントではなく、多項分布（Multinomial Distribution）に基づく $O(1)$ サンプリングを採用することで、一般的な計算環境でのギガスケール演算を実現しています。

## 📊 出力される分析結果 (Outputs)

スクリプトを実行すると `massive_scale_results` ディレクトリが作成され、以下の高解像度グラフ（PNG）と生データ（CSV）が生成されます。

* **Fig 1: Convergence to False Stability (Violin Plot)**
  * $N=10^3$ から $10^9$ への拡大に伴い、分布のゆらぎが消滅し、真実から乖離した「偽の合意点」へと極めて高い精度で収束していくプロセスを可視化。
* **Fig 2: The Violence of Absolute Numbers (Log-Log Plot)**
  * $N=10^9$ において、アノマリー（外れ値）として処理されがちな「評価1（警告シグナル）」の背後に、いかに巨大な絶対数（数千万人規模）のSOSが隠蔽されているかを示すグラフ。

## 🚀 実行方法 (Usage)

本コードは **Google Colaboratory** での実行に最適化されています。

1. `massive_scale_sim.py`（または Jupyter Notebook形式 `.ipynb`）を Google Colab にアップロードします。
2. 全てのセルを実行します。
3. 計算完了後、グラフとCSVを格納した `massive_scale_simulation_archive.zip` が自動的にダウンロードされます。

### ローカル環境での実行に関する注意
ローカルのPython環境（VSCode, JupyterLab等）で実行する場合は、Colab固有のモジュールを無効化してください。
スクリプト先頭の `from google.colab import files` および、末尾の `files.download(...)` の行をコメントアウトすることで、カレントディレクトリにZIPファイルが生成されます。

```bash
# 依存ライブラリのインストール
pip install -r requirements.txt

# スクリプトの実行
python massive_scale_sim.py
