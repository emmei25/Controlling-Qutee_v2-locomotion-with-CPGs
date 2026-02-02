import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ★ Quteeの計算式（kinematics）をインポート
from kinematics import get_qutee_target_angles, GAIT_TYPE

# 出力先
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# --- 1. データの準備 ---

# Quteeの足の定義 (Leg 0~3)
# Leg 0: FR, Leg 1: BR, Leg 2: BL, Leg 3: FL
leg_names = ["FR (Leg 0)", "BR (Leg 1)", "BL (Leg 2)", "FL (Leg 3)"]
leg_indices = [0, 1, 2, 3]

# Quteeの関節 (3 DoF)
dofs_per_leg = [
    "Shoulder", # 肩
    "Elbow",    # 肘
    "Wrist",    # 手首
]

# 3サイクル分 (3 * 2π) の時間軸
num_steps = 1000
theta_ts = np.linspace(0, 3 * 2 * np.pi, num_steps)

# ★振幅変調 (Amplitude Modulation)
# 0 (静止) から 1.0 (最大稼働) へ徐々に変化させます
r_ts = np.linspace(0, 1.0, num_steps)

# 各足の角度データを計算
joint_angles_by_leg = {}

for i, name in enumerate(leg_names):
    leg_idx = leg_indices[i]
    
    angles_list = []
    # 時系列ごとのループ
    for step in range(num_steps):
        t = theta_ts[step] # 現在の位相
        r = r_ts[step]     # 現在の振幅 (0.0 -> 1.0)
        
        # Quteeの関数は amplitude 引数を直接受け取れるため、
        # 変調された r をそのまま渡します
        angles = get_qutee_target_angles(phase=t, amplitude=r, leg_index=leg_idx)
        angles_list.append(angles)
    
    # (Step数, 3) -> (3, Step数) に転置して格納
    joint_angles_by_leg[name] = np.array(angles_list).T

# --- 2. 描画 (Visualize) ---
fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)

# 配置マッピング (ロボットを上から見た図)
layout_map = {
    "FL (Leg 3)": (0, 0),
    "FR (Leg 0)": (0, 1),
    "BL (Leg 2)": (1, 0),
    "BR (Leg 1)": (1, 1)
}

print(f"Plotting Modulated Kinematics for Mode: {GAIT_TYPE}")

for name in leg_names:
    row, col = layout_map[name]
    ax = axs[row, col]
    
    # ラジアン -> 度 (Degree) 変換
    joint_angles = np.rad2deg(joint_angles_by_leg[name])
    
    for i_dof, dof_name in enumerate(dofs_per_leg):
        # 凡例は左上(FL)だけに表示
        legend = dof_name if row == 0 and col == 0 else None
        
        # プロット
        ax.plot(theta_ts, joint_angles[i_dof, :], linewidth=1.5, label=legend)

    # X軸の設定 (一番下の行だけ)
    if row == 1: 
        ax.set_xlabel("Phase (Amplitude 0.0 -> 1.0)")
        ax.set_xticks(np.pi * np.arange(7))
        ax.set_xticklabels(["0" if x == 0 else rf"{x}$\pi$" for x in np.arange(7)])
    
    # Y軸の設定 (一番左の列だけ)
    if col == 0:
        ax.set_ylabel(r"Angle ($\degree$)")
    
    # タイトル
    ax.set_title(name)
    
    # 範囲設定
    ax.set_ylim(-100, 100)
    ax.set_yticks([-90, -45, 0, 45, 90])
    
    # グリッド
    ax.grid(True, linestyle=":", alpha=0.6)

# 全体のタイトル
fig.suptitle(f"Qutee Modulated Gait (Amplitude 0 -> 1) | Mode: {GAIT_TYPE}", fontsize=14)

# 凡例とレイアウト調整
fig.legend(loc="center right", title="Joints")
fig.tight_layout()
fig.subplots_adjust(top=0.9, right=0.85)

# 保存
filename = f"qutee_kinematics_modulated_{GAIT_TYPE.lower()}.png"
save_path = output_dir / filename
fig.savefig(save_path)

print(f"グラフを保存しました: {save_path}")