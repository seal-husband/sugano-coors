# sugano-coors

**菅野智之（2026年ロッキーズ）はなぜクアーズで二桁勝利を挙げられるのか。** Baseball Savant の指標が
ほぼ全て MLB 最低なのに結果が出ている、という出発点から、クアーズ・フィールドの特殊性で説明できるかを
Statcast（2025〜2026年、レギュラーシーズン約130万球）で検証した。

## 立てた3つの仮説

1. **BB% だけが優れている**ので、四球で出した走者を長打で返していないのでは
2. クアーズでは空気抵抗由来の変化量が減るが、**スプリットの縦変化は重力依存で影響を受けにくい**のでは
3. 変化球を低めに集めて**フライ、特に Pull Air% を減らしている**のでは

## 確かめたこと

数値は 2026-09-02 時点のスナップショット（`data/statcast_2026_through_0902.parquet`）で出したもの。
シーズン終了まで更新すると変わる（例：菅野のクアーズでのゴロの再標本化テスト `ooo_*` は、
9/2 時点では p≈0.03、全シーズンでは両側 p≈0.18）。

**クアーズそのものの効果（投手全員に共通）**

- 同じ EV・LA の打球は **+14.6 フィート**飛ぶ（回帰、n=79,718）。xwOBA は EV と LA しか入力に持たないので
  球場によらず同じ値、実 wOBA だけが上がる（EV/LA を揃えたビンで +0.042）。xwOBA < wOBA の構造的な原因。
- 三塁打は他球場の **2.35 倍**（広い外野。標高とは無関係）。
- 誘導縦変化の約 19% が失われ（2年・679組）、本塁通過高さの差は
  `+0.472 − 0.160 × pfx_z`（r = −0.80）。抗力減（飛行時間が短くなり重力落下が減る）と
  Magnus 減が釣り合う中立点は pfx_z ≈ 2.94 インチ。フォーシームは約 2 インチ低く通過する。
- 横変化は全球種で失われ、**スプリットが最大（−32.5%）**。減速（ブレーキ）も全球種で弱まる。
- そのためフォーシームのゴロ率が上がる（リーグ全体 +6.7pt、球種を混ぜると他球種の逆方向の動きに相殺されて見えない）。
  ポップフライは減る。

**菅野について**

- 仮説1：走者の少なさ（BB%）は実在するが、防御率にして 0.2〜0.3 点分。「走者あり」での長打抑制は
  分割半信頼性がほぼ 0 で、技能とは言えない。
- 仮説2：スプリットの縦の通過高さは有意に変わらない唯一の球種（p=.156）だが、横は最も失い、
  被打率・実 wOBA・xwOBA のどれでもクアーズで有利になっていない。
- 仮説3：Pull Air% は減っていない。ゴロ増加は球種構成の変化ではなく各球種自身の変化で説明される
  （構成の寄与は 2%）。
- 同じ質（EV・LA・xwOBA）のゴロがクアーズでアウトになりやすい現象は、球場効果でもロッキーズ守備でも
  リーグ規模では再現しない（4群の差分の差分、n=44,925 球）。BABIP 全体では .288 対 .281 でほぼ差がない。
- ERA が xERA を上回る傾向の年またぎ相関は小さい（r=+0.067、n=1,987、p=.003）。
  分割半信頼性は K% 0.69、BB% 0.54、実 wOBA−xwOBA 0.13。

## データ

Statcast（MLB Advanced Media）は再配布しないので `data/` と派生の結果表（`output/*.csv`）は含めない。

**statcast-data がある場合（おすすめ）**：Statcast を取得し直さず、手元の statcast-data（シーズンごとの全投球）から
切り出す。statcast-data をこのリポジトリの隣に clone するか、環境変数 `STATCAST_DATA` でその `data/` を指定する。

```
cd src
python from_statcast_data.py        # data/statcast_2025・2026・2026_through_0902・sugano_2026.parquet
python ddd_persistent_outperformers.py   # data/era_xera_panel.parquet（Savant の xERA。statcast-data には入っていない）
```

statcast-data にはオープン戦（`game_type` S）が入っていないが、分析はレギュラーシーズン（R）だけを使うので対象の球は同じ。
Savant は一部の値（`delta_run_exp` など）を後から更新するので、元の実行と数値が少し変わることがある。

**Savant から取得する場合**：次の順に作る（`src/` で実行。pybaseball で日単位に取得する。一括取得は途中の壊れた応答で全体が落ちる）。

```
cd src
python fetch_2025.py                # data/statcast_2025.parquet
python fetch_league.py              # data/statcast_2026.parquet（9/2まで）
python gg2_refresh_2026_final.py    # シーズン終了まで延長（旧ファイルは *_through_0902 に退避）
python probe_sugano.py              # data/sugano_2026.parquet
python ddd_persistent_outperformers.py   # data/era_xera_panel.parquet（Savant の xERA）
```

## スクリプト

名前の頭文字順に分析の流れに沿う。主なもの：

| | |
|---|---|
| `a_*` 球場効果、`ww_xwoba_invariance` | 同じ打球の結果の差、xwOBA の球場不変性、`vv_carry_distance` 飛距離 |
| `b_*` `n*` `o_` `p_` `q_` `dd_` | 変化量・減速・通過高さの分解、横変化、球種別 |
| `c_* cc_* bb_* yy_*` | ゴロ・フライ・Pull Air%、球種別の GB%、菅野自身の分解 |
| `t_* u_* ss_* uu_*` | ホーム/アウェイ、4群の差分の差分（球場 / 守備 / 球団） |
| `h1_*` `f_*` `s_*` | 仮説1（走者・四球・SLG・信頼性） |
| `i_* j_* l_* m_*` | 順列検定・縮小推定・検出力 |
| `jj_* kk_* ll_* nn_* oo_* pp_* qq_* rr_*` | 打球種別の内訳、wOBA・LA の mix/within 分解、ゴロの打球方向 |
| `ddd_* eee_* fff_* ggg_* hhh_* iii_* jjj_*` | 複数年の ERA−xERA、エリート/ベテラン仮説 |
| `lll_* nnn_*` | SIERA の自前計算と乖離の要因 |
| `ooo_*` | 実際の結果をリサンプルする条件付き置換検定（EV・LA・打球方向で類似球を選ぶ） |

## 注意

- 複数の途中結果は誤りを直しながら進めた（例：`jjj_rank_fixed.py` はソートの向きの誤りの修正版、
  `xx3_fatigue_fixed.py` は `pitch_number` が打席内の球数であることの修正版）。
- FanGraphs は pybaseball の `pitching_stats` が 403、直接の API は Cloudflare の検知で取れないので使っていない。
  `lll_compute_siera.py` の SIERA は 2010 年の公開式を Statcast から自前で再現したもので、
  FanGraphs の公式値とは一致しない（菅野 2026 で 4.50 対 4.87）。
- 球場効果の解釈では、クアーズでの比較に「ホームアドバンテージ」が混ざるので、
  ビジター投手の Coors 対 通常アウェイ（C−D）で球場固有の効果を分離している。

## ライセンス

MIT（コード）。Statcast のデータは含まない。
