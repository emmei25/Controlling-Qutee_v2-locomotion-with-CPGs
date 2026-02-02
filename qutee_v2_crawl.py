import time
import numpy as np
import mujoco
import mujoco.viewer
import imageio

from cpgnet import CPGNetwork
from kinematics import get_qutee_target_angles, GAIT_TYPE

def main():
    xml_path = "./Qutee_v2/simulation/robot_definition/qutee.xml"
    sim_duration = 15.0
    
    # ---------------------------------------------------------
    # 1. CPGの設定 (歩容に合わせてリズムを変える)
    # ---------------------------------------------------------
    timestep = 0.001
    intrinsic_freqs = np.ones(4) * 0.5 
    intrinsic_amps = np.ones(4) * 3.0
    convergence_coefs = np.ones(4) * 20.0

    print(f"★現在のモード: {GAIT_TYPE}")

    # === 歩容ごとの位相（足の動く順番）設定 ===
    if GAIT_TYPE == "TROT":
        print("  -> 設定: 対角線ペア歩行 (速い)")
        # Leg 0(FR) と Leg 2(BL) がペア
        # Leg 3(FL) と Leg 1(BR) がペア
        phases_vector = np.array([
            0.0,            # Leg 0
            np.pi,          # Leg 1 (逆位相)
            0.0,            # Leg 2 (Leg 0と同位相)
            np.pi           # Leg 3 (Leg 1と同位相)
        ])
        
    elif GAIT_TYPE in ["CRAWL", "SPIDER", "SPIN"]:
        print("  -> 設定: 独立シーケンス歩行 (安定/生物的)")
        # 足を1本ずつバラバラに動かす (FR -> BR -> BL -> FL)
        # クモや回転動作にはこの「ウェーブ歩行」が最適です
        phases_vector = np.array([
            0.0,                  # Leg 0 (FR)
            1.5 * np.pi,          # Leg 1 (BR) 
            0.5 * np.pi,          # Leg 2 (BL)
            1.0 * np.pi           # Leg 3 (FL)
        ])
    
    else:
        # デフォルト（万が一未定義の場合）
        phases_vector = np.zeros(4)

    # 位相差バイアスの計算
    phase_biases = phases_vector[:, None] - phases_vector[None, :]
    phase_biases = (phase_biases + np.pi) % (2 * np.pi) - np.pi
    coupling_weights = (np.abs(phase_biases) > 0) * 10.0

    # CPG初期化
    cpg = CPGNetwork(
        timestep=timestep,
        intrinsic_freqs=intrinsic_freqs,
        intrinsic_amps=intrinsic_amps,
        coupling_weights=coupling_weights,
        phase_biases=phase_biases,
        convergence_coefs=convergence_coefs,
    )

    # ---------------------------------------------------------
    # 2. MuJoCo準備 & 物理パラメータ強制上書き
    # ---------------------------------------------------------
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    print("★物理パラメータを強制最適化中...")
    
    # (A) 関節の「抵抗(Damping)」を強制的に下げる
    # XMLのデフォルト(2.0)は強すぎて動かないため、0.1(サラサラ)にします
    model.dof_damping[:] = 1.0 

    # (B) モーターの「力(KP)」を強制的に上げる
    # XMLのデフォルト(50)は弱すぎるため、500に強化します
    for i in range(model.nu):
        model.actuator_gainprm[i, 0] = 100.0  # KP
        model.actuator_gainprm[i, 1] = 10.0   # KV
        
        # Biasパラメータも整合性を取るために更新
        model.actuator_biasprm[i, 1] = -500.0
        model.actuator_biasprm[i, 2] = -10.0

    # 初期位置の設定
    if GAIT_TYPE == "SPIDER":
        data.qpos[2] = 0.04 # クモモードは重心を低くスタート
    else:
        data.qpos[2] = 0.08 # 通常は少し高く
        
    mujoco.mj_step(model, data)

    # ---------------------------------------------------------
    # 3. メインループ
    # ---------------------------------------------------------
    renderer = mujoco.Renderer(model, height=480, width=640)
    frames = []
    fps = 30
    render_interval = int(1.0 / fps / timestep)
    steps = int(sim_duration / timestep)

    print("シミュレーション開始... (Viewer画面を確認してください)")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 0.8
        viewer.cam.lookat[:] = [0, 0, 0]
        
        for i in range(steps):
            cpg.step()
            
            for leg_idx in range(4):
                # kinematics側から目標角度を取得
                target = get_qutee_target_angles(
                    cpg.curr_phases[leg_idx],
                    cpg.curr_magnitudes[leg_idx],
                    leg_idx
                )
                data.ctrl[leg_idx*3 : leg_idx*3+3] = target
            
            mujoco.mj_step(model, data)
            viewer.cam.lookat[:] = data.qpos[0:3] # カメラ追従

            if i % render_interval == 0:
                viewer.sync()
                renderer.update_scene(data, camera=viewer.cam)
                frames.append(renderer.render())

    # 保存ファイル名もモードに合わせて変更
    output_filename = f"qutee_{GAIT_TYPE.lower()}.mp4"
    print(f"動画保存中... -> {output_filename}")
    imageio.mimsave(output_filename, frames, fps=fps)
    print("完了")

if __name__ == "__main__":
    main()