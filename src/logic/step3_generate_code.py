import ast
import json
import re
from typing import Any, Dict, List, Tuple

from config import CODE_GENERATION_MODEL
from src.logic.prompts.adam_step3_prompt import (
    build_dataset_type_guidance,
    build_step3_codegen_prompt,
    build_step3_repair_prompt,
    build_step3_runtime_fix_prompt,
)
from src.utils.llm_handler import call_llm


def _force_template_codegen(prompt_profile: str) -> bool:
    profile = str(prompt_profile or "").strip().lower()
    return profile in {"template_only", "deterministic_template"}


def _is_dtype_promotion_error(message: str) -> bool:
    text = str(message or "").lower()
    patterns = [
        "dtypepromotionerror",
        "could not be promoted",
        "choicelist and default value do not have a common dtype",
        "no common dtype exists",
        "dtype incompatible with float64",
    ]
    return any(p in text for p in patterns)


def _normalize_rules_payload(rules):
    text_rules = {}
    dsl_rules = {}
    if isinstance(rules, list):
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            var_name = str(rule.get("target_variable") or rule.get("variable") or "").strip().upper()
            rule_text = str(rule.get("mapping_logic") or rule.get("rule_text") or "").strip()
            if var_name and rule_text:
                text_rules[var_name] = rule_text
            if var_name and isinstance(rule.get("rule_dsl"), dict):
                dsl_rules[var_name] = dict(rule["rule_dsl"])
        return text_rules, dsl_rules
    if isinstance(rules, dict):
        if isinstance(rules.get("legacy_rules"), dict) or isinstance(rules.get("text_rules"), dict):
            legacy = rules.get("legacy_rules") if isinstance(rules.get("legacy_rules"), dict) else rules.get("text_rules", {})
            text_rules = {str(k).strip().upper(): str(v).strip() for k, v in legacy.items() if str(k).strip() and str(v).strip()}
            raw_dsl = rules.get("dsl_rules", {})
            if isinstance(raw_dsl, dict):
                for k, v in raw_dsl.items():
                    key = str(k).strip().upper()
                    if key and isinstance(v, dict):
                        dsl_rules[key] = dict(v)
            return text_rules, dsl_rules
        text_rules = {str(k).strip().upper(): str(v).strip() for k, v in rules.items() if str(k).strip() and str(v).strip()}
        return text_rules, {}
    return {}, {}


def _infer_primary_source(target_ds, adam_class, sdtm_columns):
    target = (target_ds or "").strip().upper()
    cls = (adam_class or "").strip().upper()
    available = {str(k).upper() for k in sdtm_columns.keys()}
    if cls == "ADSL":
        return "DM" if "DM" in available else (sorted(available)[0] if available else "DM")
    suffix = target[2:] if target.startswith("AD") and len(target) > 2 else ""
    if suffix and suffix in available:
        return suffix
    for candidate in ("DM", "AE", "LB", "VS", "CM", "EX", "EG"):
        if candidate in available:
            return candidate
    return sorted(available)[0] if available else "DM"


def _infer_qs_filter_condition(target_ds):
    """根据目标数据集名称推断 QS 源域的过滤条件。"""
    target = (target_ds or "").strip().upper()
    if "ADAS" in target:
        return "QSCAT.str.contains('ADAS', case=False, na=False)"
    if "CIBC" in target or "CIBIC" in target:
        return "QSCAT.str.contains('CIBIC', case=False, na=False)"
    if "MMSE" in target:
        return "QSCAT.str.contains('MMSE', case=False, na=False)"
    if "NPI" in target:
        return "QSCAT.str.contains('NPI', case=False, na=False)"
    suffix = target.replace("ADQS", "").replace("AD", "")
    if suffix:
        return f"QSCAT.str.contains('{suffix}', case=False, na=False)"
    return ""


def _is_qs_derived(target_ds):
    """检测目标数据集是否为 QS 派生数据集。"""
    target = (target_ds or "").strip().upper()
    return target.startswith("ADQS") or "QS" in target[2:]


def _extract_rule_source_pairs(rule_text):
    pairs = re.findall(r"\b(?:SDTM\.)?([A-Z]{2,6})\.([A-Z][A-Z0-9_]*)\b", str(rule_text or "").upper())
    dedup = []
    seen = set()
    for domain, col in pairs:
        key = (domain, col)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(key)
    return dedup


def _build_source_candidates(var_name, rule_text, dsl_rule, primary_source, sdtm_columns):
    var_name = str(var_name).upper()
    available = {str(d).upper(): [str(c).upper() for c in cols] for d, cols in sdtm_columns.items()}
    candidates = []
    if isinstance(dsl_rule, dict):
        for src in dsl_rule.get("sources", []) if isinstance(dsl_rule.get("sources", []), list) else []:
            ref = str(src).strip().upper()
            if "." not in ref:
                continue
            domain, col = ref.split(".", 1)
            if domain in available and col in available[domain]:
                candidates.append((domain, col))
    for domain, col in _extract_rule_source_pairs(rule_text):
        if domain in available and col in available[domain]:
            candidates.append((domain, col))
    if primary_source in available and var_name in available[primary_source]:
        candidates.append((primary_source, var_name))
    for domain, cols in available.items():
        if var_name in cols:
            candidates.append((domain, var_name))
    if var_name == "USUBJID":
        for c in [("DM", "USUBJID"), (primary_source, "USUBJID")]:
            if c[0] in available and c[1] in available[c[0]]:
                candidates.append(c)
    elif var_name == "STUDYID":
        for c in [("DM", "STUDYID"), (primary_source, "STUDYID")]:
            if c[0] in available and c[1] in available[c[0]]:
                candidates.append(c)
    elif var_name in {"PARAM", "PARAMCD"}:
        alias = {"PARAM": ["LBTEST", "VSTEST", "EGTEST", "QSTEST"],
                 "PARAMCD": ["LBTESTCD", "VSTESTCD", "EGTESTCD", "QSTESTCD"]}.get(var_name, [])
        for domain, cols in available.items():
            for col in alias:
                if col in cols:
                    candidates.append((domain, col))
    elif var_name == "AVAL":
        for domain, cols in available.items():
            for col in ("LBSTRESN", "VSSTRESN", "EGSTRESN", "QSSTRESN"):
                if col in cols:
                    candidates.append((domain, col))
    dedup = []
    seen = set()
    for pair in candidates:
        if pair in seen:
            continue
        seen.add(pair)
        dedup.append(pair)
    return dedup


def generate_python_function(
    rules, sdtm_domains, target_ds, adam_class, dependencies, sdtm_columns,
    prompt_profile="thesis_v1", leakage_policy="list_only", repair_rounds=2,
):
    """根据规则生成可执行Python转换函数。"""
    func_name = f"transform_to_{target_ds.lower()}"
    rules_dict, dsl_rules = _normalize_rules_payload(rules)
    dataset_type_guidance = build_dataset_type_guidance(adam_class, target_ds)
    if _force_template_codegen(prompt_profile):
        return _generate_safe_fallback(
            target_ds=target_ds, adam_class=adam_class, rules=rules_dict,
            dsl_rules=dsl_rules, dependencies=dependencies, sdtm_columns=sdtm_columns)
    sdtm_columns_text = "\n".join([f"- {domain}: {cols}" for domain, cols in sdtm_columns.items()])
    dependencies_text = ", " + ", ".join([dep.lower() for dep in dependencies]) if dependencies else ""
    prompt = build_step3_codegen_prompt(
        prompt_profile=prompt_profile, leakage_policy=leakage_policy,
        target_ds=target_ds, adam_class=adam_class, func_name=func_name,
        dependencies=dependencies_text, sdtm_columns_text=sdtm_columns_text,
        text_rules="\n".join([f"- {var}: {rule}" for var, rule in rules_dict.items()]),
        dsl_rules="\n".join([f"- {var}: {dsl_rules.get(var, {})}" for var in sorted(dsl_rules.keys())]) or "N/A",
        dataset_type_guidance=dataset_type_guidance,
    )
    try:
        attempts = max(0, int(repair_rounds)) + 1
        current_prompt = prompt
        last_error = ""
        last_response = ""
        for attempt in range(attempts):
            response = call_llm(current_prompt, is_json_output=False, model_name=CODE_GENERATION_MODEL, temperature=0.1)
            last_response = response
            code = _extract_code(response)
            if _validate_generated_code(code, func_name):
                return code
            last_error = "generated code failed syntax/signature validation"
            if attempt < attempts - 1:
                current_prompt = build_step3_repair_prompt(
                    prompt_profile=prompt_profile, leakage_policy=leakage_policy,
                    target_ds=target_ds, validation_error=last_error,
                    previous_output=last_response[:5000], sdtm_columns_text=sdtm_columns_text)
    except Exception as e:
        print(f"代码生成失败: {e}")
    return _generate_safe_fallback(
        target_ds=target_ds, adam_class=adam_class, rules=rules_dict,
        dsl_rules=dsl_rules, dependencies=dependencies, sdtm_columns=sdtm_columns)



def fix_python_function(
    buggy_code: str,
    rules,
    error_message: str,
    sdtm_domains: list,
    target_ds: str,
    adam_class: str = "",
    dependencies: list = None,
    sdtm_columns: dict = None,
    full_traceback: str = "",
    prompt_profile: str = "thesis_v1",
    leakage_policy: str = "list_only",
    diagnostics: dict = None,
) -> Tuple[str, dict]:
    """使用 LLM 修复运行时出错的生成代码，返回 (fixed_code, info)。"""
    sdtm_columns = sdtm_columns or {}
    diagnostics = diagnostics or {}
    sdtm_columns_text = "\n".join(
        [f"- {domain}: {cols}" for domain, cols in sdtm_columns.items()]
    )
    diagnostics_text = json.dumps(diagnostics, ensure_ascii=False, default=str)[:3000] if diagnostics else ""

    prompt = build_step3_runtime_fix_prompt(
        prompt_profile=prompt_profile,
        leakage_policy=leakage_policy,
        buggy_code=buggy_code,
        error_message=str(error_message or ""),
        full_traceback=str(full_traceback or ""),
        sdtm_columns_text=sdtm_columns_text,
        diagnostics_text=diagnostics_text,
    )
    try:
        response = call_llm(prompt, is_json_output=False, model_name=CODE_GENERATION_MODEL, temperature=0.1)
        code = _extract_code(response)
        func_name = f"transform_to_{target_ds.lower()}"
        if _validate_generated_code(code, func_name):
            return code, {"source": "llm_fix"}
        if code.strip():
            return code, {"source": "llm_fix_unvalidated"}
    except Exception as e:
        print(f"代码修复失败: {e}")

    return buggy_code, {"source": "fix_fallback"}


def _extract_code(response):
    if "```python" in response:
        return response.split("```python")[1].split("```")[0].strip()
    if "```" in response:
        return response.split("```")[1].split("```")[0].strip()
    return response.strip()


def _validate_generated_code(code, expected_func_name):
    try:
        ast.parse(code)
        if expected_func_name not in code:
            return False
        if "def " not in code or "return " not in code:
            return False
        if "import pandas" not in code:
            return False
        return True
    except Exception as e:
        print(f"代码验证失败: {e}")
        return False


# ---------------------------------------------------------------------------
# 安全回退模板：类型分派入口
# ---------------------------------------------------------------------------

def _generate_safe_fallback(target_ds, adam_class, rules, dsl_rules, dependencies, sdtm_columns):
    """模板代码生成：根据 adam_class 分派到专用模板，回退到通用模板。"""
    cls = (adam_class or "").strip().upper()
    target = (target_ds or "").strip().upper()
    if cls == "ADSL":
        return _generate_adsl_template(target_ds, rules, dsl_rules, dependencies, sdtm_columns)
    if cls == "OCCDS":
        return _generate_occds_template(target_ds, rules, dsl_rules, dependencies, sdtm_columns)
    if _is_qs_derived(target):
        return _generate_qs_bds_template(target_ds, rules, dsl_rules, dependencies, sdtm_columns)
    if cls == "BDS":
        return _generate_bds_template(target_ds, rules, dsl_rules, dependencies, sdtm_columns)
    return _generate_generic_template(target_ds, adam_class, rules, dsl_rules, dependencies, sdtm_columns)


def _build_maps_and_func_header(target_ds, adam_class, rules, dsl_rules, dependencies, sdtm_columns):
    """返回 (func_name, params_str, primary_source, source_map_literal, dsl_map_literal, target_vars_literal)。"""
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    params_str = ", ".join(params)
    primary_source = _infer_primary_source(target_ds, adam_class, sdtm_columns)
    source_map = {}
    for var_name, rule_text in rules.items():
        normalized = str(var_name).upper()
        source_map[normalized] = _build_source_candidates(
            var_name=normalized, rule_text=rule_text,
            dsl_rule=dsl_rules.get(normalized, {}),
            primary_source=primary_source, sdtm_columns=sdtm_columns)
    source_map_literal = "{\n" + "\n".join(
        [f"        {repr(var)}: {repr(pairs)}," for var, pairs in source_map.items()]
    ) + "\n    }"
    dsl_map_literal = "{\n" + "\n".join(
        [f"        {repr(str(var).upper())}: {repr(dict(dsl_rules.get(str(var).upper(), {})))},"
         for var in source_map.keys()]
    ) + "\n    }"
    target_vars_literal = repr(list(source_map.keys()))
    return func_name, params_str, primary_source, source_map_literal, dsl_map_literal, target_vars_literal


# ---------------------------------------------------------------------------
# 共享代码片段（嵌入到生成的函数体中）
# ---------------------------------------------------------------------------

_COMMON_HELPERS = '\n'.join([
    '    def _normalize_null_token(value):',
    '        if value is None:',
    '            return pd.NA',
    '        text = str(value).strip()',
    '        if text.lower() in {"", "nan", "none", "null", "<na>", "nat"}:',
    '            return pd.NA',
    '        return value',
    '',
    '    def _normalize_key_series(df, col):',
    '        series = df[col] if col in df.columns else pd.Series([pd.NA] * len(df), index=df.index)',
    '        text = series.astype(str).str.strip()',
    '        text = text.mask(text.str.lower().isin({"", "nan", "none", "null", "<na>", "nat"}), "<NA>")',
    '        return text.str.upper()',
    '',
    '    def _key_tuples(df, key_cols):',
    '        if not key_cols:',
    '            return pd.Series([pd.NA] * len(df), index=df.index)',
    '        key_parts = [_normalize_key_series(df, key) for key in key_cols]',
    '        tuples = []',
    '        for idx in range(len(df)):',
    '            row = tuple(str(part.iloc[idx]) for part in key_parts)',
    '            tuples.append(row)',
    '        return pd.Series(tuples, index=df.index)',
])


# ---------------------------------------------------------------------------
# 共享辅助：DM 合并代码片段
# ---------------------------------------------------------------------------

def _dm_merge_snippet(sdtm_columns):
    """生成从 DM 域合并受试者级变量的代码片段。"""
    dm_cols = [c.upper() for c in sdtm_columns.get("DM", sdtm_columns.get("dm", []))]
    subject_vars = ["AGE", "AGEU", "SEX", "RACE", "ETHNIC", "ARM", "ARMCD",
                    "RFSTDTC", "RFENDTC", "COUNTRY", "ACTARM", "ACTARMCD",
                    "RFXSTDTC", "RFXENDTC"]
    available = [v for v in subject_vars if v in dm_cols]
    if not available:
        return ""
    cols_literal = repr(["USUBJID"] + available)
    return (
        "\n"
        "        # --- DM 合并受试者级变量 ---\n"
        '        dm_df = sdtm_data.get("DM", sdtm_data.get("dm", pd.DataFrame()))\n'
        '        if not dm_df.empty and "USUBJID" in dm_df.columns:\n'
        f'            dm_keep = [c for c in {cols_literal} if c in dm_df.columns]\n'
        '            dm_sub = dm_df[dm_keep].drop_duplicates(subset=["USUBJID"])\n'
        '            merge_cols = [c for c in dm_keep if c != "USUBJID" and c not in result.columns]\n'
        '            if merge_cols:\n'
        '                result = result.merge(dm_sub[["USUBJID"] + merge_cols], on="USUBJID", how="left")\n'
    )


def _available_domains(sdtm_columns):
    return {str(k).upper() for k in sdtm_columns.keys()}


# ---------------------------------------------------------------------------
# 通用模板（回退）
# ---------------------------------------------------------------------------

def _generate_generic_template(
    target_ds, adam_class, rules, dsl_rules, dependencies, sdtm_columns,
):
    """通用安全回退模板：逐变量从源域拷贝，不含类型特定逻辑。"""
    func_name, params_str, primary_source, source_map_literal, _, target_vars_literal = \
        _build_maps_and_func_header(target_ds, adam_class, rules, dsl_rules, dependencies, sdtm_columns)
    dm_snippet = _dm_merge_snippet(sdtm_columns)
    lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"def {func_name}({params_str}):",
        f'    """安全回退模板 - 通用 ({target_ds})"""',
        "    import warnings",
        '    warnings.filterwarnings("ignore")',
        _COMMON_HELPERS,
        f"    source_map = {source_map_literal}",
        f"    target_vars = {target_vars_literal}",
        "",
        f'    primary = sdtm_data.get("{primary_source}", pd.DataFrame())',
        "    if primary.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        "    result = pd.DataFrame()",
        '    if "USUBJID" in primary.columns:',
        '        result["USUBJID"] = primary["USUBJID"]',
        '    if "STUDYID" in primary.columns:',
        '        result["STUDYID"] = primary["STUDYID"]',
        "",
        "    for var in target_vars:",
        "        if var in result.columns:",
        "            continue",
        "        candidates = source_map.get(var, [])",
        "        placed = False",
        "        for domain, col in candidates:",
        '            src_df = sdtm_data.get(domain, sdtm_data.get(domain.lower(), pd.DataFrame()))',
        "            if src_df.empty or col not in src_df.columns:",
        "                continue",
        '            if "USUBJID" in src_df.columns and "USUBJID" in result.columns:',
        "                merged = result[['USUBJID']].merge(",
        "                    src_df[['USUBJID', col]].drop_duplicates(subset=['USUBJID']),",
        "                    on='USUBJID', how='left')",
        "                result[var] = merged[col].values",
        "            else:",
        "                if len(src_df) == len(result):",
        "                    result[var] = src_df[col].values",
        "            placed = True",
        "            break",
        "        if not placed and var not in result.columns:",
        "            result[var] = pd.NA",
        dm_snippet,
        "    for col in target_vars:",
        "        if col not in result.columns:",
        "            result[col] = pd.NA",
        "",
        "    return result[target_vars]",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# BDS 模板（需求 6.3, 6.4, 7.1）
# ---------------------------------------------------------------------------

def _generate_bds_template(
    target_ds, rules, dsl_rules, dependencies, sdtm_columns,
):
    """BDS 数据集模板：含 PARAMCD 映射、ABLFL 基线标记、CHG/PCHG 计算、DM 合并。"""
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    primary_source = _infer_primary_source(target_ds, "BDS", sdtm_columns)
    _, _, _, source_map_literal, _, target_vars_literal = \
        _build_maps_and_func_header(target_ds, "BDS", rules, dsl_rules, dependencies, sdtm_columns)
    dm_snippet = _dm_merge_snippet(sdtm_columns)
    lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"def {func_name}({', '.join(params)}):",
        f'    """BDS 模板 - {target_ds}"""',
        "    import warnings",
        '    warnings.filterwarnings("ignore")',
        _COMMON_HELPERS,
        f"    source_map = {source_map_literal}",
        f"    target_vars = {target_vars_literal}",
        "",
        f'    primary = sdtm_data.get("{primary_source}", pd.DataFrame())',
        "    if primary.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        "    result = primary.copy()",
        "",
        "    # --- PARAMCD / PARAM 映射 ---",
        '    for test_col, cd_col in [("LBTEST", "LBTESTCD"), ("VSTEST", "VSTESTCD"),',
        '                              ("EGTEST", "EGTESTCD"), ("QSTEST", "QSTESTCD")]:',
        "        if cd_col in result.columns:",
        '            if "PARAMCD" not in result.columns:',
        '                result["PARAMCD"] = result[cd_col]',
        '            if test_col in result.columns and "PARAM" not in result.columns:',
        '                result["PARAM"] = result[test_col]',
        "            break",
        "",
        "    # --- AVAL 映射 ---",
        '    if "AVAL" not in result.columns:',
        '        for num_col in ["LBSTRESN", "VSSTRESN", "EGSTRESN", "QSSTRESN", "STRESN"]:',
        "            if num_col in result.columns:",
        '                result["AVAL"] = pd.to_numeric(result[num_col], errors="coerce")',
        "                break",
        "",
        "    # --- ABLFL 基线标记 ---",
        '    if "ABLFL" not in result.columns and "VISITNUM" in result.columns and "USUBJID" in result.columns:',
        '        result["ABLFL"] = ""',
        '        grp_cols = ["USUBJID"]',
        '        if "PARAMCD" in result.columns:',
        '            grp_cols.append("PARAMCD")',
        "        for _, grp in result.groupby(grp_cols):",
        '            pre_trt = grp[pd.to_numeric(grp["VISITNUM"], errors="coerce").fillna(999) <= 1]',
        "            if not pre_trt.empty:",
        "                last_idx = pre_trt.index[-1]",
        '                result.loc[last_idx, "ABLFL"] = "Y"',
        "",
        "    # --- BASE ---",
        '    if "BASE" not in result.columns and "AVAL" in result.columns and "ABLFL" in result.columns:',
        '        merge_keys = ["USUBJID"] + (["PARAMCD"] if "PARAMCD" in result.columns else [])',
        '        baseline = result.loc[result["ABLFL"] == "Y", merge_keys + ["AVAL"]].copy()',
        '        baseline = baseline.rename(columns={"AVAL": "BASE"})',
        '        result = result.merge(baseline[merge_keys + ["BASE"]], on=merge_keys, how="left")',
        "",
        "    # --- CHG / PCHG 计算 ---",
        '    if "AVAL" in result.columns and "BASE" in result.columns:',
        '        aval = pd.to_numeric(result["AVAL"], errors="coerce")',
        '        base = pd.to_numeric(result["BASE"], errors="coerce")',
        '        if "CHG" not in result.columns:',
        '            result["CHG"] = aval - base',
        '        if "PCHG" not in result.columns:',
        "            pchg = pd.Series(np.nan, index=result.index)",
        "            valid = base.notna() & (base != 0)",
        "            pchg[valid] = (aval[valid] - base[valid]) / base[valid] * 100",
        '            result["PCHG"] = pchg',
        "",
        "    # --- 逐变量补充 ---",
        "    for var in target_vars:",
        "        if var in result.columns:",
        "            continue",
        "        candidates = source_map.get(var, [])",
        "        placed = False",
        "        for domain, col in candidates:",
        '            src_df = sdtm_data.get(domain, sdtm_data.get(domain.lower(), pd.DataFrame()))',
        "            if src_df.empty or col not in src_df.columns:",
        "                continue",
        '            if "USUBJID" in src_df.columns and "USUBJID" in result.columns:',
        "                merged = result[['USUBJID']].merge(",
        "                    src_df[['USUBJID', col]].drop_duplicates(subset=['USUBJID']),",
        "                    on='USUBJID', how='left')",
        "                result[var] = merged[col].values",
        "            placed = True",
        "            break",
        "        if not placed:",
        "            result[var] = pd.NA",
        dm_snippet,
        "    for col in target_vars:",
        "        if col not in result.columns:",
        "            result[col] = pd.NA",
        "",
        "    return result[[c for c in target_vars if c in result.columns]]",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# OCCDS 模板（需求 6.5, 6.6, 7.2）
# ---------------------------------------------------------------------------

def _generate_occds_template(
    target_ds, rules, dsl_rules, dependencies, sdtm_columns,
):
    """OCCDS 数据集模板：含 TRTEMFL、AOCCxxFL、MedDRA 层级映射、DM/EX 合并。"""
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    primary_source = _infer_primary_source(target_ds, "OCCDS", sdtm_columns)
    _, _, _, source_map_literal, _, target_vars_literal = \
        _build_maps_and_func_header(target_ds, "OCCDS", rules, dsl_rules, dependencies, sdtm_columns)
    dm_snippet = _dm_merge_snippet(sdtm_columns)
    domains = _available_domains(sdtm_columns)

    ex_lines = []
    if "EX" in domains:
        ex_lines = [
            "",
            "    # --- EX 合并治疗日期 ---",
            '    ex_df = sdtm_data.get("EX", sdtm_data.get("ex", pd.DataFrame()))',
            '    if not ex_df.empty and "USUBJID" in ex_df.columns:',
            "        ex_cols = ex_df.columns.tolist()",
            '        if "EXSTDTC" in ex_cols:',
            '            ex_df["_EXSTDT"] = pd.to_datetime(ex_df["EXSTDTC"], errors="coerce")',
            '            ex_first = ex_df.groupby("USUBJID")["_EXSTDT"].min().reset_index()',
            '            ex_first.columns = ["USUBJID", "TRTSDT"]',
            '            if "TRTSDT" not in result.columns:',
            '                result = result.merge(ex_first, on="USUBJID", how="left")',
            '        if "EXENDTC" in ex_cols:',
            '            ex_df["_EXENDT"] = pd.to_datetime(ex_df["EXENDTC"], errors="coerce")',
            '            ex_last = ex_df.groupby("USUBJID")["_EXENDT"].max().reset_index()',
            '            ex_last.columns = ["USUBJID", "TRTEDT"]',
            '            if "TRTEDT" not in result.columns:',
            '                result = result.merge(ex_last, on="USUBJID", how="left")',
        ]

    lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"def {func_name}({', '.join(params)}):",
        f'    """OCCDS 模板 - {target_ds}"""',
        "    import warnings",
        '    warnings.filterwarnings("ignore")',
        _COMMON_HELPERS,
        f"    source_map = {source_map_literal}",
        f"    target_vars = {target_vars_literal}",
        "",
        f'    primary = sdtm_data.get("{primary_source}", pd.DataFrame())',
        "    if primary.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        "    result = primary.copy()",
    ] + ex_lines + [
        "",
        "    # --- MedDRA 层级映射 ---",
        '    meddra_map = {"AEDECOD": "AEDECOD", "AELLT": "AELLT", "AEHLT": "AEHLT",',
        '                   "AEHLGT": "AEHLGT", "AEBODSYS": "AEBODSYS", "AESOC": "AESOC"}',
        "    for adam_col, src_col in meddra_map.items():",
        "        if adam_col not in result.columns and src_col in result.columns:",
        "            result[adam_col] = result[src_col]",
        "",
        "    # --- ASTDT / AENDT 日期解析 ---",
        '    if "ASTDT" not in result.columns:',
        '        for dt_col in ["AESTDTC", "CMSTDTC", "MHSTDTC"]:',
        "            if dt_col in result.columns:",
        '                result["ASTDT"] = pd.to_datetime(result[dt_col], errors="coerce")',
        "                break",
        '    if "AENDT" not in result.columns:',
        '        for dt_col in ["AEENDTC", "CMENDTC", "MHENDTC"]:',
        "            if dt_col in result.columns:",
        '                result["AENDT"] = pd.to_datetime(result[dt_col], errors="coerce")',
        "                break",
        "",
        "    # --- TRTEMFL 治疗期间出现标志 ---",
        '    if "TRTEMFL" not in result.columns:',
        '        if "ASTDT" in result.columns and "TRTSDT" in result.columns:',
        '            astdt = pd.to_datetime(result["ASTDT"], errors="coerce")',
        '            trtsdt = pd.to_datetime(result["TRTSDT"], errors="coerce")',
        '            trtedt = pd.to_datetime(result["TRTEDT"], errors="coerce") if "TRTEDT" in result.columns else pd.Series(pd.NaT, index=result.index)',
        "            cond = (astdt >= trtsdt) & ((astdt <= trtedt) | trtedt.isna())",
        '            result["TRTEMFL"] = np.where(cond & astdt.notna() & trtsdt.notna(), "Y", "")',
        "",
        "    # --- AOCCxxFL 首次发生标志 ---",
        '    if "USUBJID" in result.columns:',
        '        sort_col = "ASTDT" if "ASTDT" in result.columns else None',
        "        if sort_col:",
        '            result = result.sort_values(["USUBJID", sort_col], na_position="last")',
        "",
        "        # AOCCFL",
        '        if "AOCCFL" not in result.columns:',
        '            result["AOCCFL"] = ""',
        '            first_idx = result.groupby("USUBJID").head(1).index',
        '            result.loc[first_idx, "AOCCFL"] = "Y"',
        "",
        "        # AOCCSFL",
        '        soc_col = "AEBODSYS" if "AEBODSYS" in result.columns else ("AESOC" if "AESOC" in result.columns else None)',
        '        if "AOCCSFL" not in result.columns and soc_col:',
        '            result["AOCCSFL"] = ""',
        '            first_soc = result.groupby(["USUBJID", soc_col]).head(1).index',
        '            result.loc[first_soc, "AOCCSFL"] = "Y"',
        "",
        "        # AOCCPFL",
        '        pt_col = "AEDECOD" if "AEDECOD" in result.columns else None',
        '        if "AOCCPFL" not in result.columns and pt_col:',
        '            result["AOCCPFL"] = ""',
        '            first_pt = result.groupby(["USUBJID", pt_col]).head(1).index',
        '            result.loc[first_pt, "AOCCPFL"] = "Y"',
        "",
        "    # --- 逐变量补充 ---",
        "    for var in target_vars:",
        "        if var in result.columns:",
        "            continue",
        "        candidates = source_map.get(var, [])",
        "        placed = False",
        "        for domain, col in candidates:",
        '            src_df = sdtm_data.get(domain, sdtm_data.get(domain.lower(), pd.DataFrame()))',
        "            if src_df.empty or col not in src_df.columns:",
        "                continue",
        '            if "USUBJID" in src_df.columns and "USUBJID" in result.columns:',
        "                merged = result[['USUBJID']].merge(",
        "                    src_df[['USUBJID', col]].drop_duplicates(subset=['USUBJID']),",
        "                    on='USUBJID', how='left')",
        "                result[var] = merged[col].values",
        "            placed = True",
        "            break",
        "        if not placed:",
        "            result[var] = pd.NA",
        dm_snippet,
        "    for col in target_vars:",
        "        if col not in result.columns:",
        "            result[col] = pd.NA",
        "",
        "    return result[[c for c in target_vars if c in result.columns]]",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# QS BDS 模板（需求 4.3, 4.4）
# ---------------------------------------------------------------------------

def _generate_qs_bds_template(
    target_ds, rules, dsl_rules, dependencies, sdtm_columns,
):
    """QS 派生 BDS 数据集模板：在 BDS 基础上增加 QS 源域过滤。"""
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    _, _, _, source_map_literal, _, target_vars_literal = \
        _build_maps_and_func_header(target_ds, "BDS", rules, dsl_rules, dependencies, sdtm_columns)
    dm_snippet = _dm_merge_snippet(sdtm_columns)
    qs_filter = _infer_qs_filter_condition(target_ds)

    if qs_filter:
        filter_line = f'        primary = qs_raw[qs_raw.{qs_filter}].copy()'
    else:
        filter_line = '        primary = qs_raw.copy()'

    lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"def {func_name}({', '.join(params)}):",
        f'    """QS BDS 模板 - {target_ds}"""',
        "    import warnings",
        '    warnings.filterwarnings("ignore")',
        _COMMON_HELPERS,
        f"    source_map = {source_map_literal}",
        f"    target_vars = {target_vars_literal}",
        "",
        "    # --- QS 源域过滤 ---",
        '    qs_raw = sdtm_data.get("QS", sdtm_data.get("qs", pd.DataFrame()))',
        "    if qs_raw.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        '    if "QSCAT" in qs_raw.columns:',
        filter_line,
        "    else:",
        "        primary = qs_raw.copy()",
        "",
        "    if primary.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        "    result = primary.copy()",
        "",
        "    # --- PARAMCD / PARAM 映射 ---",
        '    if "PARAMCD" not in result.columns and "QSTESTCD" in result.columns:',
        '        result["PARAMCD"] = result["QSTESTCD"]',
        '    if "PARAM" not in result.columns and "QSTEST" in result.columns:',
        '        result["PARAM"] = result["QSTEST"]',
        "",
        "    # --- AVAL 映射 ---",
        '    if "AVAL" not in result.columns:',
        '        for num_col in ["QSSTRESN", "QSORRES"]:',
        "            if num_col in result.columns:",
        '                result["AVAL"] = pd.to_numeric(result[num_col], errors="coerce")',
        "                break",
        "",
        "    # --- ABLFL 基线标记 ---",
        '    if "ABLFL" not in result.columns and "VISITNUM" in result.columns and "USUBJID" in result.columns:',
        '        result["ABLFL"] = ""',
        '        grp_cols = ["USUBJID"]',
        '        if "PARAMCD" in result.columns:',
        '            grp_cols.append("PARAMCD")',
        "        for _, grp in result.groupby(grp_cols):",
        '            pre_trt = grp[pd.to_numeric(grp["VISITNUM"], errors="coerce").fillna(999) <= 1]',
        "            if not pre_trt.empty:",
        "                last_idx = pre_trt.index[-1]",
        '                result.loc[last_idx, "ABLFL"] = "Y"',
        "",
        "    # --- BASE ---",
        '    if "BASE" not in result.columns and "AVAL" in result.columns and "ABLFL" in result.columns:',
        '        merge_keys = ["USUBJID"] + (["PARAMCD"] if "PARAMCD" in result.columns else [])',
        '        baseline = result.loc[result["ABLFL"] == "Y", merge_keys + ["AVAL"]].copy()',
        '        baseline = baseline.rename(columns={"AVAL": "BASE"})',
        '        result = result.merge(baseline[merge_keys + ["BASE"]], on=merge_keys, how="left")',
        "",
        "    # --- CHG / PCHG ---",
        '    if "AVAL" in result.columns and "BASE" in result.columns:',
        '        aval = pd.to_numeric(result["AVAL"], errors="coerce")',
        '        base = pd.to_numeric(result["BASE"], errors="coerce")',
        '        if "CHG" not in result.columns:',
        '            result["CHG"] = aval - base',
        '        if "PCHG" not in result.columns:',
        "            pchg = pd.Series(np.nan, index=result.index)",
        "            valid = base.notna() & (base != 0)",
        "            pchg[valid] = (aval[valid] - base[valid]) / base[valid] * 100",
        '            result["PCHG"] = pchg',
        "",
        "    # --- 逐变量补充 ---",
        "    for var in target_vars:",
        "        if var in result.columns:",
        "            continue",
        "        candidates = source_map.get(var, [])",
        "        placed = False",
        "        for domain, col in candidates:",
        '            src_df = sdtm_data.get(domain, sdtm_data.get(domain.lower(), pd.DataFrame()))',
        "            if src_df.empty or col not in src_df.columns:",
        "                continue",
        '            if "USUBJID" in src_df.columns and "USUBJID" in result.columns:',
        "                merged = result[['USUBJID']].merge(",
        "                    src_df[['USUBJID', col]].drop_duplicates(subset=['USUBJID']),",
        "                    on='USUBJID', how='left')",
        "                result[var] = merged[col].values",
        "            placed = True",
        "            break",
        "        if not placed:",
        "            result[var] = pd.NA",
        dm_snippet,
        "    for col in target_vars:",
        "        if col not in result.columns:",
        "            result[col] = pd.NA",
        "",
        "    return result[[c for c in target_vars if c in result.columns]]",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ADSL 模板（需求 6.1, 6.2, 7.4, 7.5）
# ---------------------------------------------------------------------------

def _generate_adsl_template(
    target_ds, rules, dsl_rules, dependencies, sdtm_columns,
):
    """ADSL 数据集模板：从 DM/EX/DS 多域汇聚、AGEGR1/TRTDUR/BMIBL 派生、日期解析和 ADY。"""
    func_name = f"transform_to_{target_ds.lower()}"
    params = ["sdtm_data"] + [dep.lower() for dep in dependencies]
    _, _, _, source_map_literal, _, target_vars_literal = \
        _build_maps_and_func_header(target_ds, "ADSL", rules, dsl_rules, dependencies, sdtm_columns)
    domains = _available_domains(sdtm_columns)

    ex_lines = []
    if "EX" in domains:
        ex_lines = [
            "",
            "    # --- EX 合并治疗日期 ---",
            '    ex_df = sdtm_data.get("EX", sdtm_data.get("ex", pd.DataFrame()))',
            '    if not ex_df.empty and "USUBJID" in ex_df.columns:',
            "        ex_cols = ex_df.columns.tolist()",
            '        if "EXSTDTC" in ex_cols:',
            '            ex_df["_EXSTDT"] = pd.to_datetime(ex_df["EXSTDTC"], errors="coerce")',
            '            ex_first = ex_df.groupby("USUBJID")["_EXSTDT"].min().reset_index()',
            '            ex_first.columns = ["USUBJID", "TRTSDT"]',
            '            if "TRTSDT" not in result.columns:',
            '                result = result.merge(ex_first, on="USUBJID", how="left")',
            '        if "EXENDTC" in ex_cols:',
            '            ex_df["_EXENDT"] = pd.to_datetime(ex_df["EXENDTC"], errors="coerce")',
            '            ex_last = ex_df.groupby("USUBJID")["_EXENDT"].max().reset_index()',
            '            ex_last.columns = ["USUBJID", "TRTEDT"]',
            '            if "TRTEDT" not in result.columns:',
            '                result = result.merge(ex_last, on="USUBJID", how="left")',
        ]

    ds_lines = []
    if "DS" in domains:
        ds_lines = [
            "",
            "    # --- DS 合并处置信息 ---",
            '    ds_df = sdtm_data.get("DS", sdtm_data.get("ds", pd.DataFrame()))',
            '    if not ds_df.empty and "USUBJID" in ds_df.columns:',
            "        ds_cols = ds_df.columns.tolist()",
            '        ds_keep = [c for c in ["USUBJID", "DSDECOD", "DSTERM", "DSSTDTC"] if c in ds_cols]',
            "        if len(ds_keep) > 1:",
            '            ds_sub = ds_df[ds_keep].drop_duplicates(subset=["USUBJID"], keep="last")',
            '            merge_cols = [c for c in ds_keep if c != "USUBJID" and c not in result.columns]',
            "            if merge_cols:",
            '                result = result.merge(ds_sub[["USUBJID"] + merge_cols], on="USUBJID", how="left")',
        ]

    vs_lines = []
    if "VS" in domains:
        vs_lines = [
            "",
            "    # --- VS 合并基线身高/体重 ---",
            '    vs_df = sdtm_data.get("VS", sdtm_data.get("vs", pd.DataFrame()))',
            '    if not vs_df.empty and "USUBJID" in vs_df.columns and "VSTESTCD" in vs_df.columns:',
            '        for test_cd, adam_col in [("HEIGHT", "HEIGHTBL"), ("WEIGHT", "WEIGHTBL")]:',
            "            if adam_col not in result.columns:",
            '                vs_sub = vs_df[vs_df["VSTESTCD"] == test_cd].copy()',
            '                if "VSSTRESN" in vs_sub.columns and not vs_sub.empty:',
            '                    vs_bl = vs_sub.drop_duplicates(subset=["USUBJID"], keep="last")[["USUBJID", "VSSTRESN"]]',
            '                    vs_bl.columns = ["USUBJID", adam_col]',
            '                    vs_bl[adam_col] = pd.to_numeric(vs_bl[adam_col], errors="coerce")',
            '                    result = result.merge(vs_bl, on="USUBJID", how="left")',
        ]

    lines = [
        "import pandas as pd",
        "import numpy as np",
        "",
        f"def {func_name}({', '.join(params)}):",
        f'    """ADSL 模板 - {target_ds}"""',
        "    import warnings",
        '    warnings.filterwarnings("ignore")',
        _COMMON_HELPERS,
        f"    source_map = {source_map_literal}",
        f"    target_vars = {target_vars_literal}",
        "",
        '    dm = sdtm_data.get("DM", sdtm_data.get("dm", pd.DataFrame()))',
        "    if dm.empty:",
        "        return pd.DataFrame(columns=target_vars)",
        "",
        "    result = dm.copy()",
    ] + ex_lines + ds_lines + vs_lines + [
        "",
        "    # --- RFSTDTC / RFENDTC 日期解析 ---",
        '    for dt_col in ["RFSTDTC", "RFENDTC", "RFXSTDTC", "RFXENDTC"]:',
        "        if dt_col in result.columns:",
        '            result[dt_col] = pd.to_datetime(result[dt_col], errors="coerce")',
        "",
        "    # --- AGEGR1 / AGEGR1N 年龄分组 ---",
        '    if "AGE" in result.columns:',
        '        age = pd.to_numeric(result["AGE"], errors="coerce")',
        '        if "AGEGR1" not in result.columns:',
        "            conditions = [age < 65, (age >= 65) & (age <= 80), age > 80]",
        '            choices = ["<65", "65-80", ">80"]',
        '            result["AGEGR1"] = np.select(conditions, choices, default="")',
        '        if "AGEGR1N" not in result.columns:',
        '            agegr1n_map = {"<65": 1, "65-80": 2, ">80": 3}',
        '            result["AGEGR1N"] = result["AGEGR1"].map(agegr1n_map)',
        "",
        "    # --- TRTDUR 治疗持续天数 ---",
        '    if "TRTDUR" not in result.columns:',
        '        if "TRTSDT" in result.columns and "TRTEDT" in result.columns:',
        '            trtsdt = pd.to_datetime(result["TRTSDT"], errors="coerce")',
        '            trtedt = pd.to_datetime(result["TRTEDT"], errors="coerce")',
        '            result["TRTDUR"] = (trtedt - trtsdt).dt.days + 1',
        "",
        "    # --- BMIBL 基线 BMI ---",
        '    if "BMIBL" not in result.columns:',
        '        if "HEIGHTBL" in result.columns and "WEIGHTBL" in result.columns:',
        '            height = pd.to_numeric(result["HEIGHTBL"], errors="coerce")',
        '            weight = pd.to_numeric(result["WEIGHTBL"], errors="coerce")',
        "            height_m = height / 100.0",
        '            result["BMIBL"] = np.where((height_m > 0) & height_m.notna() & weight.notna(),',
        "                                        weight / (height_m ** 2), np.nan)",
        "",
        "    # --- ADY 分析相对天数 ---",
        '    if "ADY" in target_vars and "ADY" not in result.columns:',
        '        if "RFSTDTC" in result.columns and "TRTSDT" in result.columns:',
        '            rfstdtc = pd.to_datetime(result["RFSTDTC"], errors="coerce")',
        '            trtsdt = pd.to_datetime(result["TRTSDT"], errors="coerce")',
        "            diff = (trtsdt - rfstdtc).dt.days",
        '            result["ADY"] = np.where(diff >= 0, diff + 1, diff)',
        "",
        "    # --- 逐变量补充 ---",
        "    for var in target_vars:",
        "        if var in result.columns:",
        "            continue",
        "        candidates = source_map.get(var, [])",
        "        placed = False",
        "        for domain, col in candidates:",
        '            src_df = sdtm_data.get(domain, sdtm_data.get(domain.lower(), pd.DataFrame()))',
        "            if src_df.empty or col not in src_df.columns:",
        "                continue",
        '            if "USUBJID" in src_df.columns and "USUBJID" in result.columns:',
        "                merged = result[['USUBJID']].merge(",
        "                    src_df[['USUBJID', col]].drop_duplicates(subset=['USUBJID']),",
        "                    on='USUBJID', how='left')",
        "                result[var] = merged[col].values",
        "            placed = True",
        "            break",
        "        if not placed:",
        "            result[var] = pd.NA",
        "",
        "    for col in target_vars:",
        "        if col not in result.columns:",
        "            result[col] = pd.NA",
        "",
        "    return result[[c for c in target_vars if c in result.columns]]",
    ]
    return "\n".join(lines)
