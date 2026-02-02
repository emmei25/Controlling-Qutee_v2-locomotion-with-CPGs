import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ★ Quteeの計算式（kinematics）をインポート
# GAIT_TYPEもインポートして、現在どのモードでプロットしているか分かるようにします
from kinematics import get_qutee_target_angles, GAIT_TYPE

# 出力先
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# --- 1. データの準備 ---

# Quteeの足の定義 (Leg 0~3)
# main.py のロジックに基づく配置:
# Leg 0: FR (右前)
# Leg 1: BR (右後)
# Leg 2: BL (左後)
# Leg 3: FL (左前)
leg_names = ["FR (Leg 0)", "BR (Leg 1)", "BL (Leg 2)", "FL (Leg 3)"]
leg_indices = [0, 1, 2, 3]

# Quteeの関節 (3 DoF)
dofs_per_leg = [
    "Shoulder", # 肩 (前後スイング)
    "Elbow",    # 肘 (上げ下げ)
    "Wrist",    # 手首 (先端)
]

# 3サイクル分 (3 * 2π) の時間軸を作成
theta_ts = np.linspace(0, 3 * 2 * np.pi, 1000)

# 各足の角度データを計算
joint_angles_by_leg = {}

for i, name in enumerate(leg_names):
    leg_idx = leg_indices[i]
    
    # 時系列データを作成
    # get_qutee_target_angles は (scalar, scalar, int) -> np.array([3]) を返す
    # これを theta_ts 全体に対して計算します
    angles_list = []
    for t in theta_ts:
        # 振幅(amplitude)は 1.0 (最大) と仮定してプロット
        angles = get_qutee_target_angles(phase=t, amplitude=1.0, leg_index=leg_idx)
        angles_list.append(angles)
    
    # (Step数, 3) -> (3, Step数) に転置して格納
    joint_angles_by_leg[name] = np.array(angles_list).T

# --- 2. 描画 (Visualize) ---
# 2x2 のサブプロット (FR, FL, BR, BL の配置に合わせる)

fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)

# 配置マッピング: 
# (Row, Col)
# 0,0: FL (Leg 3) | 0,1: FR (Leg 0)
# 1,0: BL (Leg 2) | 1,1: BR (Leg 1)
# ※ロボットを上から見た図に合わせます

layout_map = {
    "FL (Leg 3)": (0, 0),
    "FR (Leg 0)": (0, 1),
    "BL (Leg 2)": (1, 0),
    "BR (Leg 1)": (1, 1)
}

print(f"Plotting Kinematics for Mode: {GAIT_TYPE}")

for name in leg_names:
    row, col = layout_map[name]
    ax = axs[row, col]
    
    # ラジアン -> 度 (Degree) 変換
    joint_angles = np.rad2deg(joint_angles_by_leg[name])
    
    for i_dof, dof_name in enumerate(dofs_per_leg):
        # 凡例は左上(FL)だけに表示してスッキリさせる
        legend = dof_name if row == 0 and col == 0 else None
        
        # プロット
        ax.plot(theta_ts, joint_angles[i_dof, :], linewidth=1.5, label=legend)

    # X軸の設定 (一番下の行だけ)
    if row == 1: 
        ax.set_xlabel("Phase")
        ax.set_xticks(np.pi * np.arange(7))
        ax.set_xticklabels(["0" if x == 0 else rf"{x}$\pi$" for x in np.arange(7)])
    
    # Y軸の設定 (一番左の列だけ)
    if col == 0:
        ax.set_ylabel(r"Angle ($\degree$)")
    
    # タイトル
    ax.set_title(name)
    
    # 範囲設定
    # Quteeはサーボの可動域が広いので -100~100 で設定
    ax.set_ylim(-100, 100)
    ax.set_yticks([-90, -45, 0, 45, 90])
    
    # グリッド
    ax.grid(True, linestyle=":", alpha=0.6)
    
    # ゼロライン（基準）を薄く引く
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)

# 全体のタイトル
fig.suptitle(f"Qutee Kinematics Patterns (Mode: {GAIT_TYPE})", fontsize=14)

# 凡例とレイアウト調整
fig.legend(loc="center right", title="Joints")
fig.tight_layout()
fig.subplots_adjust(top=0.9, right=0.85) # タイトルと凡例スペース確保

# 保存
filename = f"qutee_kinematics_{GAIT_TYPE.lower()}.png"
save_path = output_dir / filename
fig.savefig(save_path)

print(f"グラフを保存しました: {save_path}")

# 実行環境でウィンドウ表示できる場合
# plt.show()