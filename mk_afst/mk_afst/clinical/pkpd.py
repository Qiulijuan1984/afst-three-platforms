# -*- coding: utf-8 -*-
"""
PK/PD 给药建议引擎（科研演示，非临床决策依据）

  氟康唑（线性 PK，AUC/MIC 靶）：
      CL ≈ 0.23 mL/min/kg = 0.0138 L/h/kg；Vd ≈ 0.7 L/kg；F≈1
      AUC24 = DailyDose / CL      靶：AUC24/MIC ≥ 25（达标）
                                    ≥ 100（重症/高危高效靶）
      CrCl < 50 mL/min → 维持剂量减半
  米卡芬净（线性 PK，Cmax/MIC 启发式靶）：
      Cmax ≈ 7 × mg/kg (mg/L)     靶：Cmax/MIC ≥ 10（总药启发式）
      候选：100 mg / 150 mg q24h
  两性霉素B脂质体：杀菌剂，3(标准)~5(难治) mg/kg q24h，不做 MIC 驱动调整

参考文献（注释性）：
  - IDSA 2023 念珠菌病管理指南（氟康唑高剂量、棘白菌素一线）
  - Andes et al. Antimicrob Agents Chemother PK/PD of echinocandins/azoles
  - Pfaller et al. AUC/MIC targets for fluconazole
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PatientParams:
    weight_kg: float = 70.0
    age_years: int = 55
    crcl_ml_min: float = 90.0        # 肌酐清除率
    critically_ill: bool = False


@dataclass
class RegimenOption:
    drug: str
    regimen: str
    pk_metric: str
    pk_value: float
    target: str
    attained: bool
    note: str = ""


@dataclass
class PKPDResult:
    options: List[RegimenOption] = field(default_factory=list)
    primary_suggestion: str = ""
    cautions: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------

def fluconazole_advice(mic: Optional[float], p: PatientParams) -> PKPDResult:
    res = PKPDResult()
    cl = 0.0138 * p.weight_kg                        # L/h
    target_ratio = 100.0 if p.critically_ill else 25.0
    renal_note = ""
    if p.crcl_ml_min < 50:
        renal_note = "（CrCl<50：维持剂量减半已计入候选方案）"
    doses = [400, 600, 800] if not p.critically_ill else [800, 1200]
    if p.crcl_ml_min < 50:
        doses = [max(int(d / 2), 200) for d in doses]
    mic_eff = mic if mic else 2.0
    for d in doses:
        auc = d / cl                                  # mg·h/L（日剂量/清除率）
        ratio = auc / mic_eff
        res.options.append(RegimenOption(
            drug="fluconazole", regimen=f"{d} mg q24h IV",
            pk_metric="AUC24/MIC", pk_value=round(ratio, 1),
            target=f">= {target_ratio:.0f}",
            attained=ratio >= target_ratio,
            note=f"AUC24={auc:.0f} mg·h/L{renal_note}"))
    ok = [o for o in res.options if o.attained]
    res.primary_suggestion = (
        f"氟康唑 {ok[0].regimen}（AUC24/MIC 达标）" if ok
        else f"氟康唑即使最高候选剂量未达 AUC/MIC 靶 → 建议换药/联用（见 MIC 报告）")
    if mic and mic >= 16:
        res.cautions.append("MIC ≥16 µg/mL：氟康唑单药达标困难，按指南切换棘白菌素")
    res.cautions.append("研究演示用途，非临床处方依据；用药决策由临床医师终审")
    return res


def micafungin_advice(mic: Optional[float], p: PatientParams) -> PKPDResult:
    res = PKPDResult()
    mic_eff = mic if mic else 0.03
    for dose in (100, 150):
        cmax = 7.0 * dose / p.weight_kg              # mg/L（近似线性）
        ratio = cmax / mic_eff
        res.options.append(RegimenOption(
            drug="micafungin", regimen=f"{dose} mg q24h IV",
            pk_metric="Cmax/MIC", pk_value=round(ratio, 1),
            target=">= 10",
            attained=ratio >= 10,
            note=f"Cmax≈{cmax:.1f} mg/L（线性近似）"))
    ok = [o for o in res.options if o.attained]
    res.primary_suggestion = (
        f"米卡芬净 {ok[0].regimen}" if ok
        else "米卡芬净 Cmax/MIC 未达启发式靶 → 警惕 FKS 突变/棘白菌素耐药，考虑换药")
    if mic and mic >= 2:
        res.cautions.append("棘白菌素 MIC 右移：结合机制识别（FKS 突变）结果考虑两性霉素B脂质体")
    res.cautions.append("Cmax/MIC≥10 为群体启发式靶（总药），非官方折点")
    return res


def amphotericin_advice(mic: Optional[float], p: PatientParams) -> PKPDResult:
    res = PKPDResult()
    for mgkg in (3.0, 5.0):
        dose = int(mgkg * p.weight_kg)
        res.options.append(RegimenOption(
            drug="amphotericin_b_lipo", regimen=f"{dose} mg ({mgkg:g} mg/kg) q24h IV",
            pk_metric="-", pk_value=0.0, target="-", attained=True,
            note="3 mg/kg 标准，5 mg/kg 难治/脑膜炎"))
    res.primary_suggestion = f"两性霉素B脂质体 3 mg/kg q24h（杀菌剂，肾功能监测）"
    if mic and mic >= 2:
        res.cautions.append("两性霉素 MIC 升高（罕见）→ 建议复核与感染科会诊")
    res.cautions.append("脂质体制剂不需常规肾剂量调整，但需监测肾功能/电解质")
    return res


def pkpd_advice(mic_by_drug: Dict[str, Optional[float]],
                patient: PatientParams) -> Dict[str, PKPDResult]:
    out = {}
    if "fluconazole" in mic_by_drug:
        out["fluconazole"] = fluconazole_advice(mic_by_drug.get("fluconazole"), patient)
    if "micafungin" in mic_by_drug:
        out["micafungin"] = micafungin_advice(mic_by_drug.get("micafungin"), patient)
    if "amphotericin_b" in mic_by_drug:
        out["amphotericin_b"] = amphotericin_advice(mic_by_drug.get("amphotericin_b"), patient)
    return out
