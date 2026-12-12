# -*- coding: utf-8 -*-
"""
多模态数据湖（SQLite v0）

表结构对齐方案文档 L2 数据层：形态 × 药敏 × 基因组 × 临床 × 结局
v0 落库：samples / chambers / chamber_features / tracks / mic_results /
        mechanism_results / genomic / clinical_meta / outcomes
真实数据接入时字段向后兼容扩展（ALTER TABLE）。
"""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples(
  sample_id TEXT PRIMARY KEY, source TEXT, species TEXT, mechanism_truth TEXT,
  seed INTEGER, created_at TEXT, data_mode TEXT  -- sim|real
);
CREATE TABLE IF NOT EXISTS chambers(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, chamber_id TEXT,
  drug TEXT, conc REAL, n_frames INTEGER, interval_min REAL
);
CREATE TABLE IF NOT EXISTS chamber_features(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, chamber_id TEXT,
  mu_per_h REAL, growth_ratio REAL, budding_rate REAL, swelling_index REAL,
  ghost_frac REAL, inhibition REAL, stress_onset_frame INTEGER
);
CREATE TABLE IF NOT EXISTS tracks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, chamber_id TEXT,
  tid INTEGER, n_frames INTEGER, parent_tid INTEGER, is_new_bud INTEGER,
  area_growth REAL, survival REAL
);
CREATE TABLE IF NOT EXISTS mic_results(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, drug TEXT,
  mic_rule REAL, mic_fit REAL, mic_report REAL, interpretation TEXT,
  review INTEGER, uq_json TEXT, mic_early REAL, truth_mic REAL, ea INTEGER
);
CREATE TABLE IF NOT EXISTS mechanism_results(
  id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT, mechanism TEXT,
  confidence TEXT, proba_json TEXT, rules_json TEXT, truth TEXT, correct INTEGER
);
CREATE TABLE IF NOT EXISTS genomic(
  sample_id TEXT PRIMARY KEY, wg_or_panel TEXT, variants_json TEXT
);
CREATE TABLE IF NOT EXISTS clinical_meta(
  sample_id TEXT PRIMARY KEY, age INTEGER, sex TEXT, ward TEXT,
  antifungal_history TEXT, apache2 INTEGER
);
CREATE TABLE IF NOT EXISTS outcomes(
  sample_id TEXT PRIMARY KEY, day28_alive INTEGER, treatment_response TEXT,
  de_escalation INTEGER
);
"""


class DataLake:
    def __init__(self, path: str = "runs/afst_lake.db"):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------
    def insert_sample(self, sample_id: str, species: str, mechanism_truth: str,
                      seed: int, data_mode: str = "sim"):
        self.conn.execute(
            "INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?,?)",
            (sample_id, "mk_afst_v0", species, mechanism_truth, seed,
             datetime_iso(), data_mode))
        self.conn.commit()

    def insert_chamber(self, sample_id: str, chamber_id: str, drug: str, conc: float,
                       n_frames: int, interval_min: float):
        self.conn.execute("INSERT INTO chambers(sample_id,chamber_id,drug,conc,n_frames,interval_min)"
                          " VALUES (?,?,?,?,?,?)",
                          (sample_id, chamber_id, drug, conc, n_frames, interval_min))
        self.conn.commit()

    def insert_chamber_features(self, sample_id: str, chamber_id: str, cf: dict):
        self.conn.execute(
            "INSERT INTO chamber_features(sample_id,chamber_id,mu_per_h,growth_ratio,"
            "budding_rate,swelling_index,ghost_frac,inhibition,stress_onset_frame)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (sample_id, chamber_id, cf.get("mu_per_h"), cf.get("growth_ratio"),
             cf.get("budding_rate_per_h"), cf.get("swelling_index"),
             cf.get("ghost_frac"), (cf.get("raw") or {}).get("inhibition"),
             cf.get("stress_onset_frame")))
        self.conn.commit()

    def insert_mic(self, sample_id: str, drug: str, r: dict):
        self.conn.execute(
            "INSERT INTO mic_results(sample_id,drug,mic_rule,mic_fit,mic_report,"
            "interpretation,review,uq_json,mic_early,truth_mic,ea)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (sample_id, drug, r.get("mic_rule"), r.get("mic_fit"), r.get("mic_report"),
             r.get("interpretation"), int(bool(r.get("review"))),
             json.dumps(r.get("uq"), ensure_ascii=False), r.get("mic_early"),
             r.get("truth_mic"), r.get("ea")))
        self.conn.commit()

    def insert_mechanism(self, sample_id: str, m: dict):
        self.conn.execute(
            "INSERT INTO mechanism_results(sample_id,mechanism,confidence,proba_json,"
            "rules_json,truth,correct) VALUES (?,?,?,?,?,?,?)",
            (sample_id, m.get("prediction"), m.get("confidence"),
             json.dumps(m.get("proba"), ensure_ascii=False),
             json.dumps(m.get("rules"), ensure_ascii=False),
             m.get("truth"), m.get("correct")))
        self.conn.commit()

    def query(self, sql: str, params: tuple = ()):
        cur = self.conn.execute(sql, params)
        return cur.fetchall()

    def close(self):
        self.conn.close()


def datetime_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")
