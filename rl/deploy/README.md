# RLポリシー デプロイパッケージ — BT統合の設計と手順

学習済みSACポリシー（把持100%/積み上げ80-100%）をcm1ビヘイビアツリーに統合するための準備パッケージ。

## 全体アーキテクチャ

```
[BT tree xml]  <RLGrasp/> <RLStack/> <VerifyHold/>
      ↓ (ActorBT — 既存の仕組み)
[run_actor_async("rl_grasp")]  ← コマンド文字列ディスパッチ（既存）
      ↓
[ManipulatorNetwork.rl_grasp()]  ← 追加するactorコマンド
      ↓
[RLControlLoop]  ← このパッケージの中核。20Hzで:
      ├─ obs構築 (obs_builder.py)   …関節エンコーダ+知覚+順運動学
      ├─ ポリシー推論 (policy_runner.py) …torch CPU、1ms以下
      └─ EE差分→IK→関節目標 (kinematics.py) …MuJoCoを純粋な運動学計算機として使用
      ↓
[Dynamixel直接position command]  ← ★MoveItをバイパス★
```

## 最重要設計判断：MoveIt2をバイパスする

既存cm1のアーム制御はMoveIt2の「計画→実行」型（1回性のウェイポイント移動）。
**RLは20Hz連続閉ループ制御が必須**で、この方式とは根本的に相容れない。

- 解決: エピソード中はDynamixelバスへ直接position commandをストリーミング
- 正当性: Dynamixelは天然の位置サーボであり、**シムの訓練環境はまさにそれを模していた**（kp400/kv40の位置制御アクチュエータ）
- エピソード終了後は通常のMoveItベースのノードに制御が戻る

## シム→実機の対応表

| シム（訓練時） | 実機（デプロイ） |
|---|---|
| qpos/qvel（物理状態） | Dynamixel present_position/velocity |
| EE位置（mj_forwardから） | 同じ順運動学を`kinematics.py`で計算（同じURDF/モデル！） |
| キューブ位置+4mmノイズ | 知覚モジュール（cube_pose.py等）の推定位置 |
| キューブ速度 | 位置の時系列差分（ローパス付き。obs_builder内蔵） |
| キューブquat | v1ではidentity固定（※要注意・後述） |
| 位置サーボ（kp400） | Dynamixel内部位置制御（※要実測・後述） |

## 観測レイアウト（厳密・変更禁止）

`obs_builder.py` ヘッダコメント参照。55次元+goal。訓練時と1つでも順序が違うとポリシーは全く動かない。

## デプロイ手順（ロボットPC）

1. `pip install torch stable_baselines3 mujoco`（venv推奨、GPU不要）
2. このディレクトリ+`scene.xml`+チェックポイントzipを配置
3. cm1側3箇所に統合（`cm1_integration.py`を実行すると生成される）:
   - `manipulation_rl_behavior.py` → behavior/manipulation.pyに追加
   - `manipulator_rl_actor.py` → lib/actor/manipulator.pyに追加
   - `bt_catch_rl.xml` → ツリー定義の参考例
4. **アダプタ配線**（要実機作業）: read_state / send_joint_targets / perception を既存ROS配管に接続

## 実機移行前に必ず測るべきもの（Phase 2計測タスク）

1. **Dynamixel追従特性**: 20Hzで位置指令を送った時の応答遅延・オーバーシュート。シムのkp400との差分。必要ならシム側を実機に合わせて再学習（これがdigital twin思想の初めての実践になる）
2. **保持確認の分布**: 空把持 vs 実把持でのグリッパ関節角・電流。VerifyHoldノードの閾値決定
3. **知覚精度**: カメラでのキューブ位置推定誤差（mm単位）。4mmノイズ仮定の検証
4. **キューブquat問題**: v1はidentity固定だが、訓練では真値+ノイズを見せていた。影響評価が必要ならsimで「quat固定化テスト」を先にやるべき

## 安全設計（control_loop.py内蔵）

- 関節増分クランプ（0.05rad/tick ≒ 1rad/s以下）
- EEワークスペース box クランプ（テーブル・到達限界）
- 関節限界クランプ（**TODO: URDFの実値で検証**）
- 知覚喪失タイムアウトでabort

## 検証済み・未検証の正直な内訳

| 項目 | 状態 |
|---|---|
| ポリシー自体の性能（sim） | ✅ 把持100%・積み上げ80-100% |
| このパッケージの推論パス | ⚠️ sim等価テスト実施（validate_deploy.py） |
| 実機Dynamixelでの20Hzストリーミング | ❌ 未検証・最重要リスク |
| 知覚→base frame変換 | ❌ 未配線 |
| 保持確認 | ❌ 設計のみ・実測これから |
