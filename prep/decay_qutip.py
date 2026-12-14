"""QuTiP 로 계산하는 불안정 입자의 붕괴 — 린드블라드 방정식과 양자 점프(몬테카를로 파동함수).

상태: |X⟩(Z 또는 H 보손) 와 붕괴 통로 |c_i⟩.
붕괴 연산자 C_i = √Γ_i |c_i⟩⟨X|  (Γ_i = Γ · BR_i)

  mesolve : 밀도 행렬 ρ(t) 의 평균 진화 → P_X(t) = e^{−Γt},  P_i(t) = BR_i (1 − e^{−Γt})
  mcsolve : 궤적 하나하나는 어느 순간 '점프'(= 파동함수 붕괴)하여 한 통로로 떨어진다.
            점프 시각은 지수 분포, 통로 비율은 갈래비(BR).

출력: public/data/decay.json
"""
import json
import numpy as np
import qutip as qt

CHANNELS = {
    "Z": {
        "gamma": 2.4952,  # GeV
        "br": {"하드론 (q q̄)": 0.6991, "중성미자 (ν ν̄)": 0.2000, "e⁺e⁻": 0.03363, "μ⁺μ⁻": 0.03366, "τ⁺τ⁻": 0.03370},
    },
    "H": {
        "gamma": 0.0041,
        "br": {"b b̄": 0.582, "W W*": 0.214, "g g": 0.082, "τ⁺τ⁻": 0.0627, "c c̄": 0.0289, "Z Z*": 0.0262, "γ γ": 0.00227,
               "기타": 0.0019},
    },
}
HBAR = 6.582119569e-25  # GeV·s


def run(name, spec, ntraj=400):
    br = spec["br"]
    names = list(br)
    n = len(names) + 1
    X = qt.basis(n, 0)
    G = 1.0  # 시간 단위 = 1/Γ (수명)
    c_ops = [np.sqrt(G * br[k]) * qt.basis(n, i + 1) * X.dag() for i, k in enumerate(names)]
    H = qt.qzero(n)
    tlist = np.linspace(0, 5, 101)
    proj = [X * X.dag()] + [qt.basis(n, i + 1) * qt.basis(n, i + 1).dag() for i in range(len(names))]
    me = qt.mesolve(H, X * X.dag(), tlist, c_ops, e_ops=proj)
    mc = qt.mcsolve(H, X, tlist, c_ops, ntraj=ntraj, options={"keep_runs_results": False, "progress_bar": False},
                    seeds=7)
    jumps = []
    for t, w in zip(mc.col_times, mc.col_which):
        if len(t):
            jumps.append([round(float(t[0]), 4), int(w[0])])
    # 실제 수명 τ = ħ/Γ
    tau = HBAR / spec["gamma"]
    counts = np.bincount([j[1] for j in jumps], minlength=len(names))
    return {
        "name": name,
        "gammaGeV": spec["gamma"],
        "lifetime_s": tau,
        "channels": names,
        "br": [br[k] for k in names],
        "t": tlist.round(3).tolist(),
        "pX": np.real(me.expect[0]).round(5).tolist(),
        "pC": [np.real(e).round(5).tolist() for e in me.expect[1:]],
        "jumps": jumps,
        "mcFraction": (counts / max(1, counts.sum())).round(4).tolist(),
    }


if __name__ == "__main__":
    out = {k: run(k, v) for k, v in CHANNELS.items()}
    json.dump(out, open("public/data/decay.json", "w"), ensure_ascii=False, separators=(",", ":"))
    for k, v in out.items():
        print(k, "수명 %.2e s" % v["lifetime_s"], "점프", len(v["jumps"]),
              "몬테카를로 비율", v["mcFraction"][:3], "갈래비", [round(b, 3) for b in v["br"][:3]],
              "t=1 에서 P_X = %.3f (e^-1 = 0.368)" % v["pX"][20])
