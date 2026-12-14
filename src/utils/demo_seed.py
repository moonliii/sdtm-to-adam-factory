import json
import os
from typing import Dict

import pandas as pd

from core.project_manager import ProjectDataManager
from src.logic.csr.storage import CSRStorage


def _build_adsl_df() -> pd.DataFrame:
    rows = []
    for i in range(1, 25):
        trt = "Treatment" if i <= 12 else "Control"
        sex = "M" if i % 2 == 0 else "F"
        rows.append(
            {
                "STUDYID": "DEMO-101",
                "USUBJID": f"DEMO-101-{i:03d}",
                "SUBJID": f"{i:03d}",
                "TRT01A": trt,
                "TRT01P": trt,
                "ARM": trt,
                "SEX": sex,
                "AGE": 45 + (i % 15),
                "SAFFL": "Y",
                "ITTFL": "Y",
                "EFFFL": "Y",
            }
        )
    return pd.DataFrame(rows)


def _build_adae_df(adsl_df: pd.DataFrame) -> pd.DataFrame:
    events = [
        ("HEADACHE", "MILD"),
        ("DRY EYE", "MILD"),
        ("PHOTOPHOBIA", "MODERATE"),
        ("EYE PAIN", "MILD"),
        ("CONJUNCTIVAL HYPEREMIA", "MILD"),
        ("VISUAL DISTURBANCE", "MODERATE"),
    ]
    rows = []
    for i in range(1, 19):
        subj = adsl_df.iloc[(i - 1) % len(adsl_df)]
        term, sev = events[(i - 1) % len(events)]
        rows.append(
            {
                "STUDYID": subj["STUDYID"],
                "USUBJID": subj["USUBJID"],
                "AETERM": term,
                "AESEV": sev,
                "AESER": "Y" if i % 11 == 0 else "N",
                "TRT01A": subj["TRT01A"],
            }
        )
    return pd.DataFrame(rows)


def _build_advs_df(adsl_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, (_, subj) in enumerate(adsl_df.iterrows(), start=1):
        for visitn, visit in [(1, "BASELINE"), (5, "MONTH 6")]:
            base = 0.20 if subj["TRT01A"] == "Treatment" else 0.24
            delta = -0.06 if visitn == 5 and subj["TRT01A"] == "Treatment" else -0.03 if visitn == 5 else 0.0
            rows.append(
                {
                    "STUDYID": subj["STUDYID"],
                    "USUBJID": subj["USUBJID"],
                    "PARAMCD": "BCDVA",
                    "PARAM": "Best Corrected Distance Visual Acuity",
                    "VISITN": visitn,
                    "VISIT": visit,
                    "AVAL": round(base + delta + ((i % 5) - 2) * 0.005, 3),
                    "TRT01A": subj["TRT01A"],
                }
            )
    return pd.DataFrame(rows)


def _demo_transform_to_adae_code() -> str:
    return """
import pandas as pd

def transform_to_adae(sdtm_data, adsl):
    ae = sdtm_data.get("AE", pd.DataFrame()).copy()
    if ae.empty:
        return pd.DataFrame()

    out = pd.DataFrame()
    out["STUDYID"] = ae.get("STUDYID", "")
    out["USUBJID"] = ae.get("USUBJID", "")
    out["AETERM"] = ae.get("AETERM", "")
    out["AESEV"] = ae.get("AESEV", "")
    out["AESER"] = ae.get("AESER", "N")

    if isinstance(adsl, pd.DataFrame) and not adsl.empty and "USUBJID" in adsl.columns:
        trt_cols = [c for c in ["TRT01A", "TRT01P", "ARM"] if c in adsl.columns]
        if trt_cols:
            trt_map = adsl[["USUBJID", trt_cols[0]]].drop_duplicates()
            trt_map.columns = ["USUBJID", "TRTA"]
            out = out.merge(trt_map, on="USUBJID", how="left")
        else:
            out["TRTA"] = ""
    else:
        out["TRTA"] = ae.get("TRT01A", "")

    out["TRTA"] = out["TRTA"].fillna("")
    return out
""".strip()


def _demo_tfl_calc_code() -> str:
    return """
def calculate_table_stats(adam_datasets):
    result = {"_warnings": []}
    adsl = adam_datasets.get("ADSL")
    if adsl is None or len(adsl) == 0:
        result["_warnings"].append("缺少ADSL数据，无法统计样本量。")
        return result

    trt_col = get_treatment_col(adsl)
    if not trt_col:
        result["_warnings"].append("未找到治疗分组列（TRT01A/TRT01P/ARM）。")
        return result

    counts = adsl[trt_col].fillna("MISSING").astype(str).value_counts(dropna=False)
    total = int(len(adsl))
    row = {}
    for group_name, n in counts.items():
        row[str(group_name)] = safe_count_pct(n, total)
    row["Total"] = str(total)
    result["样本量 n(%)"] = row
    return result
""".strip()


def seed_demo_project(project_id: str) -> Dict[str, int]:
    dm = ProjectDataManager(project_id)
    os.makedirs(f"data/projects/{project_id}/uploads", exist_ok=True)
    os.makedirs(f"data/projects/{project_id}/tfl_images", exist_ok=True)

    adsl_df = _build_adsl_df()
    adae_df = _build_adae_df(adsl_df)
    advs_df = _build_advs_df(adsl_df)
    datasets = {"ADSL": adsl_df, "ADAE": adae_df, "ADVS": advs_df}
    dm.save_datasets(datasets)

    sap_path = f"data/projects/{project_id}/uploads/demo_sap.txt"
    with open(sap_path, "w", encoding="utf-8") as f:
        f.write(
            "DEMO SAP\n"
            "Primary endpoint: Month 6 BCDVA improvement (FAS).\n"
            "Safety endpoints: AE incidence, SAE incidence.\n"
            "Groups: Treatment vs Control.\n"
        )

    table_mapping = {
        "表10.1 受试者人口学和基线特征": [1],
        "表11.1 主要疗效终点分析（FAS）": [2],
    }
    metadata_path = f"data/projects/{project_id}/tfl_images/metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump({"table_mapping": table_mapping, "images_dir": f"data/projects/{project_id}/tfl_images"}, f, ensure_ascii=False, indent=2)

    task_adae_variables = [
        {"variable": "STUDYID", "reason": "研究标识。"},
        {"variable": "USUBJID", "reason": "受试者标识。"},
        {"variable": "AETERM", "reason": "不良事件术语。"},
        {"variable": "AESEV", "reason": "不良事件严重程度。"},
        {"variable": "AESER", "reason": "严重不良事件标志。"},
        {"variable": "TRTA", "reason": "实际治疗分组。"},
    ]

    adam_context = {
        "stage": "completed",
        "sap_path": sap_path,
        "define_path": None,
        "sdtm_data": {
            "DM": adsl_df[["STUDYID", "USUBJID", "SUBJID", "SEX", "AGE", "TRT01A"]].to_dict(),
            "AE": adae_df[["STUDYID", "USUBJID", "AETERM", "AESEV", "AESER", "TRT01A"]].to_dict(),
            "VS": advs_df[["STUDYID", "USUBJID", "PARAMCD", "VISITN", "AVAL", "TRT01A"]].to_dict(),
        },
        "generation_plan": [
            {
                "adam_dataset": "ADSL",
                "adam_class": "ADSL",
                "required_sdtm": ["DM"],
                "dependencies": [],
                "reason": "演示受试者级分析数据集。",
            },
            {
                "adam_dataset": "ADAE",
                "adam_class": "OCCDS",
                "required_sdtm": ["AE", "DM"],
                "dependencies": ["ADSL"],
                "reason": "演示不良事件分析数据集。",
            },
        ],
        "final_datasets": {"ADSL": adsl_df.to_dict()},
        "task_ADSL": {
            "current_step": 4,
            "variables": [
                {"variable": "STUDYID", "reason": "研究标识。"},
                {"variable": "USUBJID", "reason": "受试者标识。"},
                {"variable": "AGE", "reason": "人口学变量。"},
                {"variable": "SEX", "reason": "人口学变量。"},
                {"variable": "TRT01A", "reason": "治疗分组。"},
            ],
            "rules": [
                {"target_variable": "USUBJID", "mapping_logic": "直接来自 SDTM.DM.USUBJID。", "source_variables": []},
                {"target_variable": "AGE", "mapping_logic": "直接来自 SDTM.DM.AGE。", "source_variables": []},
            ],
            "generated_code": "def transform_to_adsl(sdtm_data):\n    return sdtm_data.get('DM')",
            "execution_error": None,
            "editing_mode": False,
        },
        "task_ADAE": {
            "current_step": 4,
            "original_variables": task_adae_variables,
            "variables": task_adae_variables,
            "rules": [
                {"target_variable": "USUBJID", "mapping_logic": "直接来自 SDTM.AE.USUBJID。", "source_variables": []},
                {"target_variable": "AETERM", "mapping_logic": "直接来自 SDTM.AE.AETERM。", "source_variables": []},
                {"target_variable": "TRTA", "mapping_logic": "由 ADSL.TRT01A 按 USUBJID 关联获得。", "source_variables": []},
            ],
            "generated_code": _demo_transform_to_adae_code(),
            "execution_error": None,
            "editing_mode": False,
        },
        "demo_mode": True,
    }
    dm.save_context("adam", adam_context)
    dm.update_module_status("adam", "generation", {"demo_mode": True})

    # 完整的TFL表格数据，确保CSR模块可以进入
    generated_tfls_data = {
        "表10.1 受试者人口学和基线特征": {
            "table_name": "表10.1 受试者人口学和基线特征",
            "html_content": (
                "<table border='1' cellpadding='6'><tr><th>指标</th><th>Treatment</th><th>Control</th></tr>"
                "<tr><td>N</td><td>12</td><td>12</td></tr><tr><td>年龄, Mean±SD</td><td>52.3±4.1</td><td>53.0±4.6</td></tr>"
                "<tr><td>男性, n(%)</td><td>6 (50.0)</td><td>6 (50.0)</td></tr></table>"
            ),
            "summary": "两组基线人口学特征均衡，治疗组与对照组均为12例，年龄和性别分布接近。",
            "table_structure": {},
            "image_paths": [],
        },
        "表11.1 主要疗效终点分析（FAS）": {
            "table_name": "表11.1 主要疗效终点分析（FAS）",
            "html_content": (
                "<table border='1' cellpadding='6'><tr><th>指标</th><th>Treatment</th><th>Control</th><th>Total</th></tr>"
                "<tr><td>N</td><td>12</td><td>12</td><td>24</td></tr>"
                "<tr><td>Month 6 BCDVA改善, Mean±SD</td><td>0.18±0.05</td><td>0.12±0.04</td><td>0.15±0.05</td></tr>"
                "<tr><td>p值</td><td colspan='2' style='text-align:center'>0.001</td><td>-</td></tr></table>"
            ),
            "summary": "主要疗效终点显示治疗组术后6个月BCDVA改善显著优于对照组（0.18±0.05 vs 0.12±0.04，p=0.001）。",
            "table_structure": {},
            "image_paths": [],
        },
        "表12.1 不良事件汇总表": {
            "table_name": "表12.1 不良事件汇总表",
            "html_content": (
                "<table border='1' cellpadding='6'><tr><th>不良事件类型</th><th>Treatment n(%)</th><th>Control n(%)</th></tr>"
                "<tr><td>总AE</td><td>8 (66.7)</td><td>7 (58.3)</td></tr>"
                "<tr><td>相关AE</td><td>5 (41.7)</td><td>4 (33.3)</td></tr>"
                "<tr><td>SAE</td><td>1 (8.3)</td><td>0 (0.0)</td></tr>"
                "<tr><td>导致脱落AE</td><td>0 (0.0)</td><td>1 (8.3)</td></tr></table>"
            ),
            "summary": "两组不良事件发生率相当，治疗组8例(66.7%)，对照组7例(58.3%)，均为非预期不良事件。",
            "table_structure": {},
            "image_paths": [],
        }
    }

    tfl_context = {
        "stage": "completed",  # 改为completed确保TFL已完成
        "data_source_type": "sdtm_conversion",
        "sap_path": sap_path,
        "tfl_pdf_path": "",
        "table_mapping": table_mapping,
        "adam_datasets": {k: v.to_dict() for k, v in datasets.items()},
        "generated_tfls": generated_tfls_data,
        "selected_table": "表11.1 主要疗效终点分析（FAS）",
        "generation_stage": "structure_analysis",
        "table_structure": {
            "table_type": "efficacy",
            "rows": ["样本量 n(%)", "Month 6 BCDVA改善"],
            "columns": ["Treatment", "Control", "Total"],
            "cells": [
                {"row": "样本量 n(%)", "col": "Treatment", "stat_type": "count_pct"},
                {"row": "样本量 n(%)", "col": "Control", "stat_type": "count_pct"},
                {"row": "样本量 n(%)", "col": "Total", "stat_type": "count"},
                {"row": "Month 6 BCDVA改善", "col": "Treatment", "stat_type": "mean_sd"},
                {"row": "Month 6 BCDVA改善", "col": "Control", "stat_type": "mean_sd"},
            ],
        },
        "generated_code": _demo_tfl_calc_code(),
        "sap_context": "主要疗效终点为术后6个月 BCDVA 改善量，分析人群为 FAS。",
        "image_paths": [],
        "demo_mode": True,  # 关键：确保demo_mode为True
    }
    dm.save_context("tfl", tfl_context)
    dm.update_module_status("tfl", "generation", {"demo_mode": True})

    # 初始化CSR模块数据
    storage = CSRStorage(project_id)
    tfl_snapshot = storage.build_tfl_snapshot(tfl_context)
    csr_context = storage.build_default_context(tfl_snapshot)
    csr_context["demo_mode"] = True
    csr_context["stage"] = "generation"
    csr_context["current_chapter_id"] = 1
    storage.save_context(csr_context)
    dm.update_module_status("csr", "generation", {"demo_mode": True})

    return {
        "dataset_count": len(datasets),
        "subject_count": int(len(adsl_df)),
        "tfl_count": int(len(table_mapping)),
    }
