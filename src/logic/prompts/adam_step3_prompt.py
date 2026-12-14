from typing import Dict, Optional


def _bds_code_example() -> str:
    return """
# BDS 标准处理示例：
# 1. 从源域提取参数化数据，映射 PARAMCD/PARAM
# 2. 标记基线 (ABLFL): 每个 PARAMCD 的最后一次治疗前观测
# 3. 计算 BASE: 基线时的 AVAL 值
# 4. 计算 CHG = AVAL - BASE, PCHG = CHG/BASE*100 (BASE 为 0 或缺失时 PCHG 置缺失)
# 5. 从 DM 合并受试者级变量 (AGE, SEX, RACE, SAFFL, TRTSDT, TRTEDT 等)
# 示例:
#   dm = sdtm_data['DM'][['USUBJID','AGE','SEX','RACE','ARM','RFSTDTC']].drop_duplicates(subset=['USUBJID'])
#   result = result.merge(dm, on='USUBJID', how='left')
#   result['CHG'] = result['AVAL'] - result['BASE']
#   pchg = pd.Series(np.nan, index=result.index)
#   valid = result['BASE'].notna() & (result['BASE'] != 0)
#   pchg[valid] = result.loc[valid, 'CHG'] / result.loc[valid, 'BASE'] * 100
#   result['PCHG'] = pchg
"""


def _occds_code_example() -> str:
    return """
# OCCDS 标准处理示例：
# 1. 从事件域 (AE/CM/MH) 提取记录
# 2. 合并 DM 获取受试者级变量和治疗日期 (TRTSDT, TRTEDT)
# 3. 计算 TRTEMFL: ASTDT >= TRTSDT 且 (ASTDT <= TRTEDT 或 TRTEDT 缺失) 时为 'Y'
# 4. 计算 AOCCxxFL: 按受试者+事件分组取首次记录
#    - AOCCFL: 每个受试者的首次事件
#    - AOCCSFL: 每个受试者+SOC 的首次事件
#    - AOCCPFL: 每个受试者+PT 的首次事件
# 5. 映射 MedDRA 层级变量 (AEDECOD, AELLT, AEHLT, AEHLGT, AEBODSYS, AESOC)
# 示例:
#   dm = sdtm_data['DM'][['USUBJID','AGE','SEX','RACE','RFSTDTC']].drop_duplicates(subset=['USUBJID'])
#   result = result.merge(dm, on='USUBJID', how='left')
"""


def _qs_filter_example() -> str:
    return """
# QS 派生数据集过滤示例：
# 必须先按 QSCAT 或 QSTESTCD 过滤 QS 源域，不得使用全部 QS 记录
# 示例:
#   qs_filtered = qs_df[qs_df['QSCAT'].str.contains('ADAS', case=False, na=False)]
#   或按 QSTESTCD 过滤特定问卷项目
# 过滤后再进行 BDS 标准处理 (PARAMCD 映射、基线标记、CHG/PCHG 计算)
# 从 DM 合并受试者级变量
"""


def _dm_merge_requirement() -> str:
    return (
        "\nIMPORTANT - DM merge requirement:\n"
        "For non-ADSL datasets, you MUST merge subject-level variables from the DM domain.\n"
        "Required DM variables: USUBJID, AGE, SEX, RACE, ARM, ARMCD, RFSTDTC, RFENDTC, ETHNIC, COUNTRY.\n"
        "Use: dm = sdtm_data['DM'][keep_cols].drop_duplicates(subset=['USUBJID'])\n"
        "     result = result.merge(dm, on='USUBJID', how='left')\n"
    )


def build_dataset_type_guidance(adam_class: str, target_ds: str) -> str:
    """根据数据集类型构建 Step3 代码生成的类型特定指导文本。"""
    cls = (adam_class or "").strip().upper()
    target = (target_ds or "").strip().upper()
    parts = []

    is_qs = target.startswith("ADQS") or "QS" in target[2:] if len(target) > 2 else False

    if is_qs:
        parts.append(f"\n--- Dataset Type Guidance: QS-derived BDS ({target_ds}) ---")
        parts.append(_qs_filter_example())
        parts.append(_bds_code_example())
        parts.append(_dm_merge_requirement())
    elif cls == "BDS":
        parts.append(f"\n--- Dataset Type Guidance: BDS ({target_ds}) ---")
        parts.append(_bds_code_example())
        parts.append(_dm_merge_requirement())
    elif cls == "OCCDS":
        parts.append(f"\n--- Dataset Type Guidance: OCCDS ({target_ds}) ---")
        parts.append(_occds_code_example())
        parts.append(_dm_merge_requirement())
    elif cls == "ADSL":
        # ADSL 不需要 DM 合并要求（本身基于 DM）
        pass
    else:
        # 未知类型也添加 DM 合并要求
        if cls != "ADSL":
            parts.append(_dm_merge_requirement())

    return "\n".join(parts)


def _prompt_profile_step3_guidance(prompt_profile: str, adam_class: str, target_ds: str) -> str:
    profile = (prompt_profile or "").strip().lower()
    cls = (adam_class or "").strip().upper()
    target = (target_ds or "").strip().upper()
    is_qs = target.startswith("ADQS")
    is_bds_like = cls == "BDS" or is_qs
    if profile != "thesis_v2_pivot" or not is_bds_like:
        return ""
    return (
        "\n--- Prompt Profile Guidance: thesis_v2_pivot (BDS/QS-BDS) ---\n"
        "1) Before coding, classify target structure as long / wide / hybrid.\n"
        "2) If target has many parameter-like columns, first normalize to long format, "
        "then pivot/split columns by PARAMCD/PARAM.\n"
        "3) Mapping priority is fixed: exact match > prefix match > alias match.\n"
        "4) For low-confidence mapping, do not force assignment; keep as null and add a mapping log column.\n"
        "5) Pre-output self-check is mandatory: required-column coverage, key uniqueness, and row-count anomaly warning.\n"
    )


def _leakage_guard_text(leakage_policy: str) -> str:
    policy = str(leakage_policy or "list_only").strip().lower()
    if policy == "list_only":
        return (
            "Leakage policy=list_only:\n"
            "1. Use only SDTM inputs, list-level metadata, and derivation rules.\n"
            "2. Never use or embed reference ADaM row values.\n"
            "3. Never hardcode expected benchmark output values."
        )
    return (
        f"Leakage policy={policy}:\n"
        "Do not use reference ADaM row-level values unless explicitly allowed."
    )


def build_step3_codegen_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_ds: str,
    adam_class: str,
    func_name: str,
    dependencies: str,
    sdtm_columns_text: str,
    text_rules: str,
    dsl_rules: str,
    dataset_type_guidance: str = "",
) -> str:
    profile_guidance = _prompt_profile_step3_guidance(prompt_profile, adam_class, target_ds)
    guidance_parts = [x for x in (dataset_type_guidance, profile_guidance) if x]
    joined_guidance = "\n".join(guidance_parts)
    guidance_block = f"\n{joined_guidance}\n" if guidance_parts else ""
    return f"""You are a senior Python clinical programmer.
Generate executable Python code for ADaM dataset {target_ds} ({adam_class}).
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Function signature must be:
def {func_name}(sdtm_data{dependencies}):

Available SDTM columns:
{sdtm_columns_text}

DSL rules (highest priority):
{dsl_rules}

Text rules (compatibility/backup):
{text_rules}
{guidance_block}
Hard constraints:
1. Use real input only; no synthetic/mock data.
2. Safe column access checks required.
3. Numeric conversion uses errors='coerce' when needed.
4. Merge/join must define explicit keys and avoid cartesian product.
5. Return pandas.DataFrame.
6. Include try/except with traceback.
7. ADSL output must satisfy one row per USUBJID.
8. Respect DSL first; if DSL unavailable use text rule fallback.
9. Do not use np.select/np.where with mixed string and numeric branches unless all branches + default are explicitly cast to a shared dtype.
10. If assigning string labels (e.g. "<18", "LOW", "HIGH"), cast target Series to object/string first; never write string directly into float dtype columns.
11. Prefer pandas mask/where/map for categorical labeling to avoid numpy dtype promotion errors.

Return code only.
"""


def build_step3_repair_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    target_ds: str,
    validation_error: str,
    previous_output: str,
    sdtm_columns_text: str,
) -> str:
    return f"""Repair Step3 code generation output for {target_ds}.
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Validation error:
{validation_error}

Available SDTM columns:
{sdtm_columns_text}

Previous output:
{previous_output}

Repair constraints:
1. Avoid np.select/np.where mixed dtype branches.
2. If categorical labels are used, cast destination Series to object/string first.
3. Keep function signature and business intent unchanged.

Return complete executable Python code only.
"""


def build_step3_runtime_fix_prompt(
    *,
    prompt_profile: str,
    leakage_policy: str,
    buggy_code: str,
    error_message: str,
    full_traceback: str,
    sdtm_columns_text: str,
    diagnostics_text: str = "",
) -> str:
    return f"""You are a Python debugging expert for clinical pipelines.
Prompt profile: {prompt_profile}

{_leakage_guard_text(leakage_policy)}

Buggy code:
```python
{buggy_code}
```

Error message:
{error_message}

Traceback:
{full_traceback or "N/A"}

Available SDTM columns:
{sdtm_columns_text}

Diagnostics:
{diagnostics_text or "N/A"}

Fix requirements:
1. Keep valid business logic unchanged.
2. Add type/column guards to prevent runtime failures.
3. Avoid cartesian merge/join.
4. ADSL output must keep USUBJID unique.
5. Return full executable Python code only.
6. If traceback indicates dtype promotion or np.select type conflict, rewrite conditional assignment using pandas-safe object/string workflow (or unify dtype explicitly before np.select).
"""


def leakage_guard_text(leakage_policy: str) -> str:
    return _leakage_guard_text(leakage_policy)
