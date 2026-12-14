import re
from typing import Any, Dict, List, Tuple

import pandas as pd

from config import CHAT_MODEL_NAME, CODE_GENERATION_MODEL
from src.utils.llm_handler import call_llm


class SmartStatsCalculator:
    """智能统计计算引擎 - 基于SAP和数据结构动态生成计算逻辑"""

    def __init__(self, adam_datasets: Dict[str, pd.DataFrame], sap_context: str, max_repair_rounds: int = 2):
        self.adam_datasets = {
            str(name).upper(): df
            for name, df in adam_datasets.items()
            if isinstance(df, pd.DataFrame)
        }
        self.sap_context = sap_context or ""
        self.max_repair_rounds = max(0, int(max_repair_rounds))
        self.exec_datasets = self._prepare_exec_datasets()
        self.data_summary = self._generate_data_summary()

    def _prepare_exec_datasets(self) -> Dict[str, pd.DataFrame]:
        """为统计执行补齐常见分组列别名，降低键名漂移导致的失败率。"""
        prepared: Dict[str, pd.DataFrame] = {}
        trt_candidates = ["TREAT", "TRT01A", "TRT01P", "TRTA", "TRTAN", "ARM", "ARMCD", "GROUP", "GRP"]

        for name, df in self.adam_datasets.items():
            work = df.copy()
            cols_upper = {str(col).upper(): col for col in work.columns}

            def _pick(candidates: List[str]) -> str:
                for candidate in candidates:
                    if candidate in cols_upper:
                        return cols_upper[candidate]
                return ""

            picked_treat = _pick(trt_candidates)
            if picked_treat:
                if "TREAT" not in cols_upper:
                    work["TREAT"] = work[picked_treat]
                if "TRT01A" not in cols_upper:
                    work["TRT01A"] = work[picked_treat]
                if "TRT01P" not in cols_upper:
                    work["TRT01P"] = work[picked_treat]
                if "GROUP" not in cols_upper:
                    work["GROUP"] = work[picked_treat]

            prepared[name] = work
        return prepared

    def _generate_data_summary(self) -> str:
        """生成ADaM数据结构摘要"""
        summary = []
        for name, df in self.exec_datasets.items():
            cols = list(df.columns)
            summary.append(f"{name}: {cols[:15]}{'...' if len(cols) > 15 else ''}")
        return "\n".join(summary)

    def _generate_detailed_data_info(self, required_datasets: List[str]) -> str:
        """生成详细的数据集信息（仅结构化摘要，不包含原始行值）"""
        detailed_info = []

        for dataset_name in required_datasets:
            if dataset_name in self.exec_datasets:
                df = self.exec_datasets[dataset_name]
                info = f"\n**{dataset_name}数据集详情**:\n"
                info += f"- 记录数: {len(df)}\n"
                info += f"- 所有列名: {list(df.columns)}\n"

                if len(df.columns) > 0:
                    dtype_info = {col: str(df[col].dtype) for col in df.columns}
                    missing_ratio = {
                        col: round(float(df[col].isna().mean()), 4) for col in df.columns
                    }
                    info += f"- 列类型: {dtype_info}\n"
                    info += f"- 缺失率: {missing_ratio}\n"

                detailed_info.append(info)
            else:
                detailed_info.append(f"\n**{dataset_name}数据集**: 不可用\n")

        return "\n".join(detailed_info)

    def _identify_required_datasets(self, table_structure: Dict[str, Any]) -> List[str]:
        """使用LLM根据表格结构和SAP内容识别需要的数据集"""
        available_datasets = sorted(self.exec_datasets.keys())
        if not available_datasets:
            return []

        prompt = f"""你是临床数据专家，请根据表格结构和SAP内容判断生成该表格需要哪些 ADaM 数据集。

**表格结构**：
{table_structure}

**SAP相关内容**：
{self.sap_context[:800]}

**可用的ADaM数据集**：
{available_datasets}

请分析表格内容和统计需求，从可用数据集中选择最相关的数据集。
请只返回数据集名称列表，用逗号分隔："""

        try:
            response = call_llm(prompt, model_name=CHAT_MODEL_NAME)
            print("\n=== 识别需要哪些ADAM数据集输出 ===")
            print(response)
            print("=== 结束 ===")
            if not response or response.startswith("Error calling LLM API"):
                return available_datasets

            tokens = re.split(r"[,，\n\r\t ]+", response.strip())
            wanted = [x.strip().upper() for x in tokens if x.strip()]
            valid = [name for name in wanted if name in available_datasets]
            return valid if valid else available_datasets
        except Exception:
            return available_datasets

    @staticmethod
    def _extract_python_code(text: str) -> str:
        if not text:
            return ""
        if "```python" in text:
            return text.split("```python", 1)[1].split("```", 1)[0].strip()
        if "```" in text:
            return text.split("```", 1)[1].split("```", 1)[0].strip()
        return text.strip()

    def generate_calculation_code(self, table_structure: Dict[str, Any]) -> str:
        """根据表格结构和SAP生成统计计算代码"""
        required_datasets = self._identify_required_datasets(table_structure)
        detailed_data_info = self._generate_detailed_data_info(required_datasets)

        prompt = f"""你是临床数据统计专家，请根据表格结构和SAP分析计划生成Python统计计算代码。

**表格结构**：
{table_structure}

**SAP相关内容**：
{self.sap_context[:1500]}

**可用ADaM数据结构概览**：
{self.data_summary}

**详细数据集信息**：
{detailed_data_info}

**任务**：
1. 分析表格需要的统计指标类型
2. 根据SAP确定分析人群、分组变量、统计方法
3. 仅使用实际存在的列名，不能假设字段
4. 缺失变量/数据时，输出空字符串""并写入 '_warnings'
5. 返回完整可执行函数

**强约束**：
- 函数名必须为 `calculate_table_stats(adam_datasets)`
- 返回值必须是字典，形如 `{{"row": {{"col": "value"}}, "_warnings": []}}`
- 治疗分组列必须通过 `get_treatment_col(df)` 或 `first_existing_col(df, [...])` 获取，禁止硬编码 `TREAT`
- 统计检验前必须先检查数据维度和样本量（例如列联表至少2x2，且总和>0）
- 卡方检验前优先使用 `safe_crosstab` 和 `safe_chi2_pvalue`，不满足条件时返回空值并写入 `_warnings`
- 不要对普通 `Index` 结果直接 `unstack`；优先使用 `pd.crosstab` 或 `pivot_table`
- 禁止直接 `astype(int)` 转换潜在缺失列；必须使用 `pd.to_numeric(..., errors='coerce').fillna(0).astype(int)`
- 不得抛异常中断；所有异常都写入 `_warnings` 后继续

请直接输出完整Python代码："""

        try:
            response = call_llm(prompt, model_name=CODE_GENERATION_MODEL)
            print("\n=== 统计计算代码生成器输出 ===")
            print(response)
            print("=== 结束 ===")

            code = self._extract_python_code(response)
            if not code or code.startswith("Error calling LLM API"):
                return self._generate_fallback_code(table_structure)
            return code
        except Exception:
            return self._generate_fallback_code(table_structure)

    def _run_calculation_code(self, calculation_code: str) -> Tuple[Dict[str, Any], str]:
        """执行统计代码，返回(result, error_message)。"""
        original_series_unstack = getattr(pd.Series, "unstack", None)

        def _safe_series_unstack(series: pd.Series, *args, **kwargs):
            try:
                return original_series_unstack(series, *args, **kwargs)
            except Exception as e:
                if "index must be a MultiIndex" not in str(e):
                    raise
                fallback_col = str(series.name) if series.name is not None else "value"
                fallback = series.to_frame(name=fallback_col).T
                fill_value = kwargs.get("fill_value", None)
                if fill_value is not None:
                    fallback = fallback.fillna(fill_value)
                return fallback

        try:
            if callable(original_series_unstack):
                pd.Series.unstack = _safe_series_unstack

            def safe_count_pct(count: Any, total: Any) -> str:
                try:
                    c = float(count)
                    t = float(total)
                    if t <= 0:
                        return f"{int(c)} (0.00%)"
                    return f"{int(c)} ({c * 100.0 / t:.2f}%)"
                except Exception:
                    return ""

            def first_existing_col(df: pd.DataFrame, candidates: List[str]) -> str:
                cols_upper = {str(col).upper(): col for col in df.columns}
                for candidate in candidates:
                    matched = cols_upper.get(str(candidate).upper())
                    if matched is not None:
                        return matched
                return ""

            def get_treatment_col(df: pd.DataFrame) -> str:
                return first_existing_col(df, ["TREAT", "TRT01A", "TRT01P", "TRTA", "TRTAN", "ARM", "ARMCD", "GROUP", "GRP"])

            def safe_int_series(series: Any):
                try:
                    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)
                except Exception:
                    if hasattr(series, "index"):
                        return pd.Series([0] * len(series), index=series.index)
                    return pd.Series([0])

            def safe_crosstab(index_series: Any, column_series: Any) -> pd.DataFrame:
                try:
                    tab = pd.crosstab(index_series, column_series, dropna=False)
                    if tab is None or tab.empty:
                        return pd.DataFrame()
                    return tab
                except Exception:
                    return pd.DataFrame()

            def safe_chi2_pvalue(crosstab_df: pd.DataFrame):
                try:
                    from scipy.stats import chi2_contingency

                    if crosstab_df is None or crosstab_df.empty:
                        return None
                    if crosstab_df.shape[0] < 2 or crosstab_df.shape[1] < 2:
                        return None
                    observed = crosstab_df.to_numpy()
                    if observed.size == 0 or observed.sum() <= 0:
                        return None
                    _, pvalue, _, _ = chi2_contingency(crosstab_df)
                    return float(pvalue)
                except Exception:
                    return None

            exec_globals = {
                "pd": pd,
                "np": __import__("numpy"),
                "adam_datasets": self.exec_datasets,
                "safe_count_pct": safe_count_pct,
                "first_existing_col": first_existing_col,
                "get_treatment_col": get_treatment_col,
                "safe_int_series": safe_int_series,
                "safe_crosstab": safe_crosstab,
                "safe_chi2_pvalue": safe_chi2_pvalue,
            }

            exec(calculation_code, exec_globals)

            if "calculate_table_stats" not in exec_globals:
                return {}, "未找到 calculate_table_stats 函数。"

            result = exec_globals["calculate_table_stats"](self.adam_datasets)
            if not isinstance(result, dict):
                return {}, f"calculate_table_stats 返回结果类型错误: {type(result)}"

            warnings = result.get("_warnings", [])
            if not isinstance(warnings, list):
                warnings = [str(warnings)]
            result["_warnings"] = [str(x) for x in warnings if str(x).strip()]
            return result, ""
        except Exception as e:
            return {}, str(e)
        finally:
            if callable(original_series_unstack):
                pd.Series.unstack = original_series_unstack

    def _fix_calculation_code(self, calculation_code: str, error_message: str) -> str:
        """基于错误信息让模型修复统计代码（单轮）。"""
        fix_prompt = f"""你是Python统计代码修复器。请修复下面的代码，要求保持函数签名不变。

错误信息：
{error_message}

原始代码：
```python
{calculation_code}
```

必须满足：
1. 函数名仍是 calculate_table_stats(adam_datasets)
2. 返回dict，且包含 '_warnings' 列表
3. 分组列必须使用 get_treatment_col 或 first_existing_col 获取，不要硬编码 TREAT
4. 不允许对普通Index对象直接unstack
5. 统计检验前检查输入合法性（含空样本/全缺失/2x2条件）
6. 不允许直接 astype(int) 处理潜在缺失列，改用 pd.to_numeric(...).fillna(0).astype(int)
7. 卡方检验建议通过 safe_crosstab + safe_chi2_pvalue 执行
8. 遇到缺失数据时写入'_warnings'，不要抛异常

只输出可执行的Python代码。"""

        response = call_llm(fix_prompt, model_name=CODE_GENERATION_MODEL, temperature=0.2)
        fixed_code = self._extract_python_code(response)
        if not fixed_code or fixed_code.startswith("Error calling LLM API"):
            return ""
        if "def calculate_table_stats" not in fixed_code:
            return ""
        return fixed_code

    def _build_fallback_stats(self, error_message: str) -> Dict[str, Any]:
        """当模型代码无法执行时，返回最小可用统计结果，避免流程完全失败。"""
        result: Dict[str, Any] = {
            "_warnings": [f"统计计算代码执行失败: {error_message}"],
            "_calc_execution_status": "fallback",
            "_calc_error": str(error_message),
            "统计计算状态": {"状态": "失败后回退", "说明": "已使用最小可用统计摘要"},
        }
        if not self.adam_datasets:
            result["统计计算状态"]["说明"] = "无可用ADaM数据集。"
            return result

        if "ADSL" in self.adam_datasets:
            base_name = "ADSL"
        else:
            base_name = sorted(self.adam_datasets.keys())[0]

        base_df = self.exec_datasets.get(base_name, self.adam_datasets[base_name])
        overview: Dict[str, str] = {"数据集": base_name, "记录数": str(len(base_df))}

        trt_candidates = ["TRT01A", "TRT01P", "TRTA", "TRTAN", "ARM", "ARMCD", "GROUP", "GRP"]
        cols_upper = {str(col).upper(): col for col in base_df.columns}
        trt_col = ""
        for name in trt_candidates:
            if name in cols_upper:
                trt_col = cols_upper[name]
                break

        if trt_col:
            counts = (
                base_df[trt_col]
                .fillna("MISSING")
                .astype(str)
                .value_counts(dropna=False)
                .head(8)
            )
            for group_name, n in counts.items():
                overview[f"{trt_col}={group_name}"] = str(int(n))
        else:
            result["_warnings"].append(f"{base_name} 缺少常见分组列（如 TRT01A/TRT01P/ARM）。")

        result["样本量概览"] = overview
        return result

    def execute_calculation(self, calculation_code: str) -> Dict[str, Any]:
        """执行统计计算代码，并在失败时自动修复+回退。"""
        result, error_message = self._run_calculation_code(calculation_code)
        if not error_message:
            result.setdefault("_warnings", [])
            result["_calc_execution_status"] = "ok"
            result["_calc_error"] = ""
            print("\n=== 统计计算执行结果 ===")
            print(f"结果类型: {type(result)}")
            print(f"结果内容: {result}")
            if "_warnings" in result and result["_warnings"]:
                print(f"警告信息: {result['_warnings']}")
            print("=== 结束 ===")
            return result

        print("\n=== 统计计算执行失败 ===")
        print(f"错误: {error_message}")
        print(f"代码: {calculation_code[:500]}...")
        print("=== 结束 ===")

        fixed_code = calculation_code
        current_error = error_message
        for repair_round in range(self.max_repair_rounds):
            candidate = self._fix_calculation_code(fixed_code, current_error)
            if not candidate:
                break
            fixed_code = candidate
            result, current_error = self._run_calculation_code(fixed_code)
            if not current_error:
                result.setdefault("_warnings", [])
                result["_warnings"].append(f"统计代码自动修复成功（轮次 {repair_round + 1}）。")
                result["_calc_execution_status"] = "repaired"
                result["_calc_error"] = ""
                print("\n=== 统计计算自动修复成功 ===")
                print(f"修复轮次: {repair_round + 1}")
                print("=== 结束 ===")
                return result

        return self._build_fallback_stats(current_error)

    def _generate_fallback_code(self, table_structure: Dict[str, Any]) -> str:
        """生成回退代码"""
        return """
def calculate_table_stats(adam_datasets):
    result = {"_warnings": []}
    try:
        if "ADSL" in adam_datasets:
            adsl = adam_datasets["ADSL"]
            trt_col = get_treatment_col(adsl)

            overview = {"记录数": str(len(adsl))}
            if trt_col:
                counts = adsl[trt_col].fillna("MISSING").astype(str).value_counts(dropna=False)
                for k, v in counts.head(8).items():
                    overview[f"{trt_col}={k}"] = str(int(v))
            else:
                result["_warnings"].append("ADSL缺少常见治疗分组列。")
            result["样本量概览"] = overview
        else:
            result["_warnings"].append("缺少ADSL，无法计算标准分组统计。")
    except Exception as e:
        result["_warnings"].append(str(e))
    return result
"""
