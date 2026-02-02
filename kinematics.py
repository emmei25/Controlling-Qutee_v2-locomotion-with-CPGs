import numpy as np

# ==========================================
# ★ここを変えて動きを選んでください★
# "TROT"   : 対角線ペアで速く歩く（通常移動・おすすめ）
# "CRAWL"  : 1本ずつ足を出して安定して歩く
# "SPIN"   : その場で回転する
# "SPIDER" : 重心を低くし、肘を上げたM字姿勢で這う
# ==========================================
GAIT_TYPE = "SPIDER" 

def get_qutee_target_angles(phase, amplitude, leg_index):
    """
    Qutee 多機能歩行ジェネレーター (統合版)
    """
    
    # ----------------------------------------------------
    # 1. 進行方向の定義 (Direction Sign)
    # ----------------------------------------------------
    direction_sign = 0.0
    
    if GAIT_TYPE == "SPIN":
        # === 回転モード ===
        # 全ての足が「時計回り」方向に地面を蹴る
        if leg_index == 0: direction_sign = -1.0 
        if leg_index == 1: direction_sign = -1.0
        if leg_index == 2: direction_sign = -1.0
        if leg_index == 3: direction_sign = -1.0
        
    else:
        # === 移動モード (TROT, CRAWL, SPIDER) ===
        # 仮想X型配置：斜め前（Leg0とLeg3の間）を正面として進む
        # 右サイド (Leg 0, 1)
        if leg_index == 0: direction_sign = -1.0 # 右前
        if leg_index == 1: direction_sign = 1.0  # 右後
        
        # 左サイド (Leg 3, 2)
        if leg_index == 3: direction_sign = -1.0 # 左前
        if leg_index == 2: direction_sign = 1.0  # 左後

    # ----------------------------------------------------
    # 2. パラメータ設定 (姿勢・歩幅)
    # ----------------------------------------------------
    
    # デフォルト設定 (通常歩行)
    base_elbow = 0.0   # 肘の基本角度
    base_wrist = 0.0   # 手首の基本角度
    stance_push = 0.5 * amplitude # 接地時の押し込み強さ
    
    if GAIT_TYPE == "SPIDER":
        # --- クモモード設定 ---
        target_deg = 90.0  # 大股
        lift_amp = 2.0 * amplitude
        
        # ★クモ特有のM字姿勢
        # 肘を上げ(0.5)、手首を下げる(0.5)
        base_elbow = 0.5
        base_wrist = 0.5
        # 重心を低く保つため、接地時の押し込みはゼロ（屈んだまま）
        stance_push = 0.0 

    elif GAIT_TYPE == "TROT":
        # --- トロット設定 ---
        target_deg = 30.0  # 小股で速く
        lift_amp = 0.8 * amplitude
    
    else: 
        # --- クロール / 回転 / その他 ---
        target_deg = 45.0  # 中くらい
        lift_amp = 0.8 * amplitude

    # ラジアン変換
    target_rad = np.deg2rad(target_deg)
    scale_shoulder = target_rad * amplitude 

    # ----------------------------------------------------
    # 3. 軌道生成
    # ----------------------------------------------------
    phi = phase % (2 * np.pi)
    swing_ratio = 0.6
    swing_limit = 2 * np.pi * swing_ratio
    
    angle_shoulder = 0.0
    angle_elbow = 0.0
    angle_wrist = 0.0

    if phi < swing_limit:
        # === Swing Phase (足上げ) ===
        t = phi / swing_limit
        lift_signal = np.sin(t * np.pi)
        
        if GAIT_TYPE == "SPIDER":
            # クモ: 肘をさらに高く上げ、手首は脱力させる
            angle_elbow = base_elbow + lift_signal * lift_amp
            angle_wrist = base_wrist - lift_signal * 0.2
        else:
            # 通常: 単純に持ち上げる
            angle_elbow = base_elbow + lift_signal * lift_amp
            angle_wrist = base_wrist + lift_signal * lift_amp # 手首も上げて引っ掛かり防止

        # 肩: 前へ
        angle_shoulder = t * scale_shoulder * direction_sign + 0.2

    else:
        # === Stance Phase (接地) ===
        t = (phi - swing_limit) / (2 * np.pi - swing_limit)
        
        if GAIT_TYPE == "SPIDER":
            # クモ: M字姿勢をキープして地面を掴む
            angle_elbow = base_elbow
            angle_wrist = base_wrist + 0.1 # 少し爪を立てる
        else:
            # 通常: 足を伸ばして突っ張る (-stance_push)
            angle_elbow = -stance_push 
            angle_wrist = -stance_push 

        # 肩: 後ろへ (推進力)
        current_stance_pos = 1.0 - t
        angle_shoulder = current_stance_pos * scale_shoulder * direction_sign

    return np.array([angle_shoulder, angle_elbow, angle_wrist])