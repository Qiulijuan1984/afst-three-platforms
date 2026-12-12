# -*- coding: utf-8 -*-
"""
形态动力学特征提取（Morphodynamics）

从「分割+追踪」结果提取三级特征：
  A. 群体级：生长曲线、比生长速率 μ、倍增时间、相对抑制率
  B. 单细胞级：出芽率、伸长/体积增长速率、分裂间隔、肿胀、存活
  C. 机制签名：stress_onset / recovery_index(外排泵) / swelling(棘白+FKS)
              / death_index(两性霉素) / smoothness(ERG11_mut)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..vision.track import Track


@dataclass
class ChamberFeatures:
    chamber_id: str
    drug: str
    conc: float
    interval_min: float

    # 群体
    count_curve: np.ndarray = None            # 活细胞数/帧（ghost 不计）
    mu_per_h: float = 0.0                    # 对数期比生长速率
    doubling_min: float = 0.0
    growth_ratio: float = 1.0                # N_end/N_0
    # 单细胞
    n_new_buds: int = 0
    budding_rate_per_h: float = 0.0          # 新芽/(初始细胞·h)
    median_area_growth: float = 0.0          # 轨迹中位 dlog(area)/dt
    division_intervals: float = 0.0          # 两次出芽平均间隔（有 ≥2 芽的母轨迹）
    swelling_index: float = 0.0              # 面积增长而无分裂 + 长宽比增大
    max_aspect_ratio: float = 1.0
    ghost_frac: float = 0.0
    track_survival_frac: float = 1.0
    # 机制签名
    mu_first_hour: float = 0.0
    mu_last_two_hours: float = 0.0
    stress_onset_frame: int = -1             # μ 首次掉到对照 50% 以下的帧
    raw: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 基础拟合工具
# ---------------------------------------------------------------------------

def fit_mu(counts: np.ndarray, interval_min: float, frames: Optional[np.ndarray] = None):
    """对生长曲线 log(N) 做线性回归 → μ(/h)。counts<=0 置为 0.5 避免 log 爆炸"""
    n = np.clip(counts.astype(float), 0.5, None)
    t_h = (frames if frames is not None else np.arange(len(counts))) * interval_min / 60.0
    if len(n) < 3 or np.ptp(n) == 0:
        return 0.0
    A = np.vstack([t_h, np.ones_like(t_h)]).T
    slope, _ = np.linalg.lstsq(A, np.log(n), rcond=None)[0]
    return float(max(slope, 0.0))


# ---------------------------------------------------------------------------
# 微室特征
# ---------------------------------------------------------------------------

def chamber_features(chamber_id: str, drug: str, conc: float,
                     per_frame_obs: List[List], tracks: List[Track],
                     interval_min: float) -> ChamberFeatures:
    """per_frame_obs: 每帧 CellObservation 列表（来自 segment）"""
    cf = ChamberFeatures(chamber_id=chamber_id, drug=drug, conc=conc,
                         interval_min=interval_min)
    T = len(per_frame_obs)

    # --- 群体计数（排除 ghost 样外观） ---
    counts = np.array([sum(1 for o in fr if not o.is_ghost_like) for fr in per_frame_obs],
                      dtype=float)
    cf.count_curve = counts
    cf.growth_ratio = float(counts[-1] / max(counts[0], 1))
    cf.mu_per_h = fit_mu(counts, interval_min)
    cf.doubling_min = (np.log(2) / cf.mu_per_h * 60.0) if cf.mu_per_h > 0 else float("inf")

    t_h = np.arange(T) * interval_min / 60.0
    cf.mu_first_hour = fit_mu(counts[t_h <= 1.0], interval_min,
                              frames=np.arange(len(counts[t_h <= 1.0])))
    cf.mu_last_two_hours = fit_mu(counts[t_h >= (t_h[-1] - 2.0)], interval_min,
                                  frames=np.arange(len(counts))[-len(counts[t_h >= (t_h[-1] - 2.0)]):])

    # --- 单细胞轨迹特征 ---
    def _valid(tr):
        n_ghost = sum(1 for o in tr.obs if o.is_ghost_like)
        return tr.duration_frames >= 2 and n_ghost <= tr.duration_frames // 2

    good_tracks = [tr for tr in tracks if _valid(tr)]
    n0 = max(counts[0], 1)
    cf.n_new_buds = sum(1 for tr in good_tracks
                        if tr.is_new_bud and tr.duration_frames >= 2)
    span_h = T * interval_min / 60.0
    cf.budding_rate_per_h = cf.n_new_buds / (n0 * span_h)

    grows, aspects, surv = [], [], []
    for tr in good_tracks:
        a = tr.area_series()
        tt = np.array([o.frame for o in tr.obs]) * interval_min / 60.0
        if len(a) >= 3:
            A = np.vstack([tt, np.ones_like(tt)]).T
            slope, _ = np.linalg.lstsq(A, np.log(np.clip(a, 1, None)), rcond=None)[0]
            grows.append(slope)
        ar = [o.eccentricity for o in tr.obs]
        if ar:
            aspects.append(float(np.mean(ar)))
        surv.append(tr.last_frame / (T - 1))
    cf.median_area_growth = float(np.median(grows)) if grows else 0.0
    cf.track_survival_frac = float(np.mean(surv)) if surv else 0.0

    # 肿胀：全程覆盖的母轨迹，无子代分裂且体积持续增长（出芽失败+肿胀 = 棘白特征）
    # 排除正常细胞周期体积增长：完成分裂的母轨迹通过 parent 链接或面积骤降剔除
    mother_tracks = [tr for tr in good_tracks if not tr.is_new_bud]
    bud_parents = set(tr.parent for tr in good_tracks if tr.parent is not None)
    swollen_logs = []
    n_mother_cov = 0
    for tr in mother_tracks:
        if tr.first_frame > 2 or tr.duration_frames < T - 3:
            continue                            # 未全程覆盖，不参与
        n_mother_cov += 1
        if tr.tid in bud_parents:
            continue                            # 有分裂子代 → 非肿胀
        a = tr.area_series()
        if len(a) >= 4:
            lg = float(np.log(np.clip(a[-1], 1, None) / np.clip(a[0], 1, None)))
            if lg >= 0.15:
                swollen_logs.append(lg)
    if n_mother_cov:
        frac = len(swollen_logs) / n_mother_cov
        cf.swelling_index = frac * (float(np.median(swollen_logs)) if swollen_logs else 0.0)
    cf.max_aspect_ratio = float(np.max(aspects)) if aspects else 1.0

    # ghost 比例
    ghost_last = sum(1 for o in per_frame_obs[-1] if o.is_ghost_like)
    cf.ghost_frac = ghost_last / max(len(per_frame_obs[-1]), 1)

    cf.raw = {"counts": counts.tolist()}
    return cf


# ---------------------------------------------------------------------------
# 相对抑制率 + 机制签名（需要对照孔）
# ---------------------------------------------------------------------------

def inhibition_curve(feat_by_conc: List[ChamberFeatures],
                     control: ChamberFeatures) -> List[ChamberFeatures]:
    """给每个药物浓度微室标注相对抑制率（CLSI 视觉读法的数字化基础）"""
    g_ctrl = max(control.growth_ratio, 1e-3)
    mu_ctrl = max(control.mu_per_h, 1e-6)
    for cf in feat_by_conc:
        g_ratio = max(cf.growth_ratio, 1e-3)
        inhib_gr = 1.0 - (g_ratio / g_ctrl)
        inhib_mu = 1.0 - (cf.mu_per_h / mu_ctrl)
        cf.raw["inhibition_growth"] = float(np.clip(inhib_gr, -0.2, 1.0))
        cf.raw["inhibition_mu"] = float(np.clip(inhib_mu, -0.2, 1.0))
        # 综合抑制 = 两者取均值（稳健化）
        cf.raw["inhibition"] = float(np.clip((inhib_gr + inhib_mu) / 2.0, -0.2, 1.0))
        # 应激起始帧（连续两窗低于对照 50% 才确认，抗计数噪声）
        win = 3
        cc = cf.count_curve
        on = -1
        below = []
        for k in range(len(cc) - win):
            seg_mu = fit_mu(cc[k:k + win + 1], cf.interval_min, frames=np.arange(win + 1))
            below.append(seg_mu < 0.5 * mu_ctrl)
        for k in range(len(below) - 1):
            if below[k] and below[k + 1]:
                on = k
                break
        cf.stress_onset_frame = on
    return feat_by_conc


def mechanism_signature(drug_feats: dict, control: ChamberFeatures,
                        phenotype_mic_est: dict, wt_base: dict = None) -> dict:
    """
    跨药物签名向量（供 mechanism 分类器）：
      fluco_mic_norm / mica_mic_norm / ambo_mic_norm : MIC / WT 参考中位
      fluco_recovery : 亚MIC孔 max((mu_后2h - mu_前1h)/mu_ctrl)   → 外排泵
      mica_swelling  : 棘白 ≥ WT-MIC 孔的最大 swelling_index      → FKS 机制读出
      ambo_death     : 两性霉素孔最大 ghost_frac                   → 杀菌响应
      fluco_smoothness: 亚MIC孔应激起始帧的均值(越大越平滑=无应激) → ERG11_mut
    wt_base：菌株类型野生型基线（慢生长菌株如隐球菌需独立基线；默认白念）
    """
    from ..predict.mic import WT_MEDIAN_MIC
    base = wt_base or WT_MEDIAN_MIC
    mu_ctrl = max(control.mu_per_h, 1e-6)
    sig = {
        "fluco_mic_norm": phenotype_mic_est.get("fluconazole", 0.5) / base["fluconazole"],
        "mica_mic_norm": phenotype_mic_est.get("micafungin", 0.03) / base["micafungin"],
        "ambo_mic_norm": phenotype_mic_est.get("amphotericin_b", 0.5) / base["amphotericin_b"],
    }
    # 外排泵恢复信号 / 平滑度：仅取明确亚 MIC（抑制 3%~40%）的唑类孔
    rec = []
    smooth = []
    for cf in drug_feats.get("fluconazole", []):
        inh = cf.raw.get("inhibition", 0.0)
        if 0.03 <= inh <= 0.40:
            rec.append((cf.mu_last_two_hours - cf.mu_first_hour) / mu_ctrl)
            smooth.append(float(cf.stress_onset_frame))
    sig["fluco_recovery"] = float(np.max(rec)) if rec else 0.0
    sig["fluco_smoothness"] = float(np.mean([s if s > 0 else 99 for s in smooth])) if smooth else 99.0
    # 棘白肿胀（FKS 机制读出）
    sw = [cf.swelling_index for cf in drug_feats.get("micafungin", [])
          if cf.raw.get("inhibition", 0.0) >= 0.5]
    sig["mica_swelling"] = float(np.max(sw)) if sw else 0.0
    # 两性死亡
    de = [cf.ghost_frac for cf in drug_feats.get("amphotericin_b", [])
          if cf.raw.get("inhibition", 0.0) >= 0.5]
    sig["ambo_death"] = float(np.max(de)) if de else 0.0
    return sig
