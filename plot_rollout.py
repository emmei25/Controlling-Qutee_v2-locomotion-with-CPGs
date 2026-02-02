import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# CPGクラスと、現在の設定(GAIT_TYPE)をインポート
from cpgnet import CPGNetwork
from kinematics import GAIT_TYPE

# 出力先
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. CPGの設定 (main.py と同じロジックで自動構築)
# ---------------------------------------------------------
timestep = 0.002
# 分かりやすくするために周波数を少し下げてシミュレーションします
intrinsic_freqs = np.ones(4) * 1.0  
intrinsic_amps = np.ones(4) * 1.0
convergence_coefs = np.ones(4) * 20.0

print(f"★現在のモード: {GAIT_TYPE}")

# === 位相差行列の構築 ===
if GAIT_TYPE == "TROT":
    # 対角線ペア (0と2が同位相、1と3が同位相)
    phases_vector = np.array([0.0, np.pi, 0.0, np.pi])
    print("  -> 設定: TROT (対角線同時)")

elif GAIT_TYPE in ["CRAWL", "SPIDER", "SPIN"]:
    # バラバラに動く (FR -> BR -> BL -> FL)
    phases_vector = np.array([
        0.0,            # FR
        1.5 * np.pi,    # BR
        0.5 * np.pi,    # BL
        1.0 * np.pi     # FL
    ])
    print("  -> 設定: SPIDER/WAVE (順次動作)")

else:
    phases_vector = np.zeros(4)

# 行列計算 (main.pyと同じ)
phase_biases = phases_vector[:, None] - phases_vector[None, :]
phase_biases = (phase_biases + np.pi) % (2 * np.pi) - np.pi
coupling_weights = (np.abs(phase_biases) > 0) * 5.0

# ネットワーク初期化
network = CPGNetwork(
    timestep=timestep,
    intrinsic_freqs=intrinsic_freqs,
    intrinsic_amps=intrinsic_amps,
    coupling_weights=coupling_weights,
    phase_biases=phase_biases,
    convergence_coefs=convergence_coefs,
)

# ---------------------------------------------------------
# 2. シミュレーション (時間の経過による変化を記録)
# ---------------------------------------------------------
duration = 4.0  # 4秒間
num_steps = int(duration / timestep)

phase_hist = np.empty((num_steps, 4))
magnitude_hist = np.empty((num_steps, 4))

# 足の名前定義
leg_names = ["FR (Leg0)", "BR (Leg1)", "BL (Leg2)", "FL (Leg3)"]
colors = ["red", "orange", "blue", "cyan"] # グラフの色分け

for i in range(num_steps):
    network.step()
    phase_hist[i, :] = network.curr_phases
    magnitude_hist[i, :] = network.curr_magnitudes

# ---------------------------------------------------------
# 3. 描画 (Visualize)
# ---------------------------------------------------------
fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
t = np.arange(num_steps) * timestep

# --- 上段: 位相 (Phase) のプロット ---
# 0 ~ 2π のノコギリ波になります
for i in range(4):
    # 見やすくするために少し線をずらす、または太さを変えるなどの工夫も可能ですが
    # ここではそのままプロットします
    axs[0].plot(t, phase_hist[:, i] % (2 * np.pi), 
                linewidth=1.5, label=leg_names[i], color=colors[i], alpha=0.8)

axs[0].set_yticks([0, np.pi, 2 * np.pi])
axs[0].set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
axs[0].set_ylabel("Phase (Rad)")
axs[0].set_title(f"CPG Phase Synchronization ({GAIT_TYPE})")
axs[0].grid(True, linestyle=":", alpha=0.6)
axs[0].legend(loc="upper right", fontsize="small")

# --- 下段: 振幅 (Magnitude) のプロット ---
# 0 から 1 に収束していく様子
for i in range(4):
    axs[1].plot(t, magnitude_hist[:, i], linewidth=1.5, label=leg_names[i], color=colors[i])

axs[1].set_ylabel("Amplitude (Magnitude)")
axs[1].set_xlabel("Time (s)")
axs[1].set_title("Amplitude Convergence")
axs[1].grid(True, linestyle=":", alpha=0.6)
axs[1].set_ylim(0, 1.2)

plt.tight_layout()

# 画像として保存
filename = f"qutee_cpg_rollout_{GAIT_TYPE.lower()}.png"
save_path = output_dir / filename
fig.savefig(save_path)
print(f"CPGグラフを保存しました: {save_path}")

# plt.show()