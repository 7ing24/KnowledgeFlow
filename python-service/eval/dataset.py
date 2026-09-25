"""数据集构建 — 从知识库父子块自动生成评测 QA 对

关键设计:
  - QA 生成用 qwen-turbo（与被测的 qwen-plus 分离，避免自评偏差）
  - 采样子块 + 对应父块作为 context，父块提供完整语境，问题聚焦子块
  - 三种难度: simple(40%) / complex(30%) / multi-hop(30%)

输出格式 (与 synthetic_qa_bk.json 一致):
  {id, question, difficulty, ground_truth, relevant_chunk_ids, evidence}
"""

import json
import os
import re
import logging
import random
from typing import List, Dict, Any

from langchain_community.llms import Tongyi

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ── 三种难度的 prompt ──────────────────────────────────────────

SIMPLE_PROMPT = """你是一个专业的QA测试集生成器。根据以下文本片段，生成{n}个 simple 类型的问题。

simple 问题定义：依赖单个 chunk 就能回答的事实性问题或定义性问题。答案能直接从片段中找到。

要求：
1. 问题是自然语言提问，类似真实用户会问的问题
2. 问题必须能用提供的【目标子块】中的内容直接回答
3. 【父块上下文】仅用于理解语境，问题应聚焦于【目标子块】
4. 如果原文是代码，请生成关于代码功能、设计思路、算法原理的问题，而不是变量名、参数值
5. 问题用中文
6. ground_truth 必须是精炼的直接答案（不要照搬原文，用简洁的自然语言概括）
7. evidence 必须是从【目标子块】中摘取的、支撑答案的关键原句（尽量保留原文措辞）

【父块上下文】（仅提供语境，不要直接从中出题）：
{parent_context}

【目标子块】（请聚焦于此生成问题）：
{child_context}

严格返回JSON数组（不要其他文字），每个对象包含 question、difficulty、ground_truth、evidence 四个字段：
[{{"question": "完整的中文问题", "difficulty": "simple", "ground_truth": "精炼的答案", "evidence": "支撑答案的原文关键句"}}]"""

COMPLEX_PROMPT = """你是一个专业的QA测试集生成器。根据以下文本片段，生成{n}个 complex 类型的问题。

complex 问题定义：依赖单个 chunk 的理解性问题，可能需要因果推导、流程总结、原理分析等深层理解。

要求：
1. 问题是自然语言提问，类似真实用户会问的问题
2. 问题必须能用提供的【目标子块】中的内容回答，但需要理解其深层含义
3. 【父块上下文】仅用于理解语境，问题应聚焦于【目标子块】
4. 如果原文是代码，请生成关于代码功能、设计思路、算法原理的问题，而不是变量名、参数值
5. 问题用中文
6. ground_truth 必须是精炼的直接答案（不要照搬原文，用简洁的自然语言概括）
7. evidence 必须是从【目标子块】中摘取的、支撑答案的关键原句（尽量保留原文措辞）

【父块上下文】（仅提供语境，不要直接从中出题）：
{parent_context}

【目标子块】（请聚焦于此生成问题）：
{child_context}

严格返回JSON数组（不要其他文字），每个对象包含 question、difficulty、ground_truth、evidence 四个字段：
[{{"question": "完整的中文问题", "difficulty": "complex", "ground_truth": "精炼的答案", "evidence": "支撑答案的原文关键句"}}]"""

MULTI_HOP_PROMPT = """你是一个专业的QA测试集生成器。根据以下多个文本片段，生成{n}个 multi-hop 类型的问题。

multi-hop 问题定义：依赖2-3个 chunk 才能回答的多跳推理问题，可能涉及跨段落对比、流程依赖关系、信息整合等。

要求：
1. 问题是自然语言提问，类似真实用户会问的问题
2. 问题必须综合多个【目标子块】的信息才能完整回答
3. 【父块上下文】仅用于理解语境，问题应聚焦于【目标子块】
4. 如果原文是代码，请生成功能对比、架构分析、流程依赖等问题
5. 问题用中文
6. ground_truth 必须是精炼的直接答案（不要照搬原文，用简洁的自然语言概括）
7. evidence 必须是从各【目标子块】中摘取的、支撑答案的关键原句（尽量保留原文措辞）

{chunks_text}

严格返回JSON数组（不要其他文字），每个对象包含 question、difficulty、ground_truth、evidence 四个字段：
[{{"question": "完整的中文问题", "difficulty": "multi-hop", "ground_truth": "精炼的答案", "evidence": "支撑答案的原文关键句"}}]"""


class EvalDatasetBuilder:
    """从知识库父子块生成评测数据集

    采样流程:
      1. 从 Milvus 随机采样子块（带 parent_id）
      2. 按 parent_id 分组，查 MySQL 获取父块文本
      3. 父块提供语境，问题聚焦子块生成

    难度分配 (n 个问题):
      - simple (40%): 依赖单个子块的事实性/定义性问题
      - complex (30%): 依赖单个子块的理解性问题（因果推导、流程总结）
      - multi-hop (30%): 依赖 2-3 个子块的多跳推理问题
    """

    DIFFICULTY_RATIO = {"simple": 0.4, "complex": 0.3, "multi-hop": 0.3}

    def __init__(self, seed: int = 42):
        from core.config import config
        self._api_key = config.DASHSCOPE_API_KEY
        self._qa_llm_model = "qwen-turbo"
        self._seed = seed

    def _get_qa_llm(self) -> Tongyi:
        return Tongyi(model_name=self._qa_llm_model, api_key=self._api_key, streaming=False)

    def build(self, n: int = 100, output_name: str = "synthetic_qa.json") -> List[Dict[str, Any]]:
        """一站式构建: 采样父子块 → LLM 生成 QA → 保存"""
        existing = self.load(output_name)
        if len(existing) >= n and self._validate(existing[:n]):
            logger.info(f"Using cached dataset: {len(existing[:n])} samples")
            random.seed(self._seed)
            random.shuffle(existing)
            return existing[:n]

        child_groups = self._sample_child_groups(n)
        if not child_groups:
            logger.error("No child chunks found in knowledge base")
            return []

        logger.info(f"Sampled {len(child_groups)} child groups, generating QA with {self._qa_llm_model}...")

        dataset = self._generate_qa(child_groups, n)

        if not dataset:
            logger.error("LLM generated 0 QA pairs")
            return []

        self._save(dataset, output_name)
        logger.info(f"Saved {len(dataset)} QA pairs to {output_name}")
        return dataset

    @staticmethod
    def _validate(dataset: List[Dict]) -> bool:
        """校验数据集格式完整性"""
        return all(
            d.get("question")
            and d.get("ground_truth")
            and d.get("relevant_chunk_ids")
            and d.get("evidence")
            for d in dataset
        )

    # ── 采样 ──────────────────────────────────────────────────

    def _sample_child_groups(self, n: int) -> List[Dict[str, Any]]:
        """从 Milvus 采样子块，按 parent_id 分组，附带父块文本

        返回列表，每项:
          {
            "parent_id": str,
            "parent_text": str,        # 父块文本（提供语境）
            "children": [              # 该父块下的子块列表
              {"child_id": str, "child_text": str, "doc_id": int, "chunk_index": int},
              ...
            ]
          }
        """
        try:
            from core.mysql_client import mysql_client
            from core.config import config
            from pymilvus import MilvusClient
            import os

            milvus_uri = os.getenv("MILVUS_URI", "")
            if not milvus_uri:
                milvus_uri = f"http://{config.MILVUS_HOST}:{config.MILVUS_PORT}"
            milvus_token = os.getenv("MILVUS_TOKEN", "")
            collection_name = os.getenv("MILVUS_COLLECTION_NAME", "ai_knowledge_collection")

            client = MilvusClient(uri=milvus_uri, token=milvus_token, timeout=300)

            # 随机采样子块（取 parent_id 和 content）
            sample_size = min(n * 5, 500)  # 多采一些，后续分组
            results = client.query(
                collection_name=collection_name,
                filter="",
                output_fields=["id", "doc_id", "chunk_index", "content", "parent_id"],
                limit=sample_size,
            )

            if not results:
                logger.warning("Milvus query returned 0 child chunks")
                return []

            # 按 parent_id 分组
            by_parent: Dict[str, List[Dict]] = {}
            for r in results:
                pid = r.get("parent_id", "")
                if not pid:
                    continue
                by_parent.setdefault(pid, []).append({
                    "child_id": r["id"],
                    "child_text": r.get("content", ""),
                    "doc_id": r.get("doc_id", 0),
                    "chunk_index": r.get("chunk_index", 0),
                })

            # 查 MySQL 获取父块文本
            parent_ids = list(by_parent.keys())
            parent_rows = mysql_client.get_parent_chunks_by_ids(parent_ids)
            parent_map = {r["parent_id"]: r.get("chunk_text", "") for r in parent_rows}

            # 组装结果，跳过无父块文本或无子块的
            groups = []
            for pid, children in by_parent.items():
                parent_text = parent_map.get(pid, "")
                if not parent_text or not children:
                    continue
                groups.append({
                    "parent_id": pid,
                    "parent_text": parent_text,
                    "children": children,
                })

            random.seed(self._seed)
            random.shuffle(groups)
            logger.info(f"Sampled {len(groups)} parent groups with {sum(len(g['children']) for g in groups)} child chunks")
            return groups

        except Exception as e:
            logger.warning(f"Child chunk sampling failed: {e}")
            import traceback
            traceback.print_exc()
            return []

    # ── QA 生成 ──────────────────────────────────────────────

    def _generate_qa(self, child_groups: List[Dict], n: int) -> List[Dict]:
        """按三种难度比例生成 QA 对

        - simple/complex: 从单个子块生成，取 parent 提供语境
        - multi-hop: 从 2-3 个不同 parent 的子块生成跨段落问题
        """
        llm = self._get_qa_llm()

        # 按比例分配各难度数量
        n_simple = max(1, round(n * self.DIFFICULTY_RATIO["simple"]))
        n_complex = max(1, round(n * self.DIFFICULTY_RATIO["complex"]))
        n_multi = max(1, n - n_simple - n_complex)

        logger.info(f"Target: simple={n_simple}, complex={n_complex}, multi-hop={n_multi}")

        dataset: List[Dict] = []
        qid = 1

        # ── simple + complex: 逐子块生成 ──
        # 展平所有子块，随机打乱
        single_items = []
        for group in child_groups:
            for child in group["children"]:
                single_items.append({
                    "parent_id": group["parent_id"],
                    "parent_text": group["parent_text"],
                    "child": child,
                })
        random.shuffle(single_items)

        simple_target_per_chunk = max(1, n_simple // max(len(single_items), 1))
        complex_target_per_chunk = max(1, n_complex // max(len(single_items), 1))

        simple_count, complex_count = 0, 0

        for i, item in enumerate(single_items):
            if simple_count >= n_simple and complex_count >= n_complex:
                break

            child_text = item["child"]["child_text"]
            parent_text = item["parent_text"]

            # 跳过纯代码 chunk
            if self._is_code_chunk(child_text):
                continue

            # 截断过长文本
            parent_text = parent_text[:3000]
            child_text = child_text[:2000]

            # 生成 simple
            if simple_count < n_simple:
                count = min(simple_target_per_chunk, n_simple - simple_count)
                questions = self._invoke_llm(
                    llm, SIMPLE_PROMPT, count, parent_text, child_text
                )
                for q in questions:
                    entry = self._build_entry(
                        qid, q, item["child"], item["parent_id"]
                    )
                    if entry:
                        dataset.append(entry)
                        qid += 1
                        simple_count += 1
                    if simple_count >= n_simple:
                        break

            # 生成 complex
            if complex_count < n_complex:
                count = min(complex_target_per_chunk, n_complex - complex_count)
                questions = self._invoke_llm(
                    llm, COMPLEX_PROMPT, count, parent_text, child_text
                )
                for q in questions:
                    entry = self._build_entry(
                        qid, q, item["child"], item["parent_id"]
                    )
                    if entry:
                        dataset.append(entry)
                        qid += 1
                        complex_count += 1
                    if complex_count >= n_complex:
                        break

            if (i + 1) % 20 == 0:
                logger.info(f"[{i + 1}/{len(single_items)}] simple={simple_count}, complex={complex_count}")

        # ── multi-hop: 组合多个子块生成 ──
        multi_count = 0
        multi_groups = self._build_multi_hop_groups(child_groups, n_multi)
        for group_combo in multi_groups:
            if multi_count >= n_multi:
                break

            questions = self._invoke_multi_hop_llm(llm, group_combo)
            for q in questions:
                entry = self._build_multi_hop_entry(qid, q, group_combo)
                if entry:
                    dataset.append(entry)
                    qid += 1
                    multi_count += 1
                if multi_count >= n_multi:
                    break

        logger.info(f"Total: {len(dataset)} QA pairs (simple={simple_count}, complex={complex_count}, multi-hop={multi_count})")
        return dataset

    def _build_multi_hop_groups(self, child_groups: List[Dict], n_multi: int) -> List[List[Dict]]:
        """构建 multi-hop 问题所需的子块组合（每个组合取 2-3 个不同 parent 的子块）"""
        # 过滤有多个子块的 parent，或多个 parent
        valid_groups = [g for g in child_groups if g["children"]]
        if len(valid_groups) < 2:
            logger.warning("Not enough parent groups for multi-hop questions")
            return []

        random.shuffle(valid_groups)
        combos = []
        for i in range(min(n_multi * 2, len(valid_groups) - 1)):
            # 取 2-3 个不同的 parent group
            k = random.choice([2, 3])
            selected = random.sample(valid_groups, min(k, len(valid_groups)))
            combo = []
            for g in selected:
                child = random.choice(g["children"])
                combo.append({
                    "parent_id": g["parent_id"],
                    "parent_text": g["parent_text"][:2000],
                    "child": child,
                })
            combos.append(combo)
        return combos

    def _invoke_multi_hop_llm(self, llm: Tongyi, combo: List[Dict]) -> List[Dict]:
        """调用 LLM 生成 multi-hop 问题"""
        chunks_text_parts = []
        for i, item in enumerate(combo, 1):
            chunks_text_parts.append(
                f"【父块上下文 {i}】（仅提供语境）：\n{item['parent_text']}\n\n"
                f"【目标子块 {i}】（请聚焦于此生成问题）：\n{item['child']['child_text']}"
            )
        chunks_text = "\n\n---\n\n".join(chunks_text_parts)
        prompt = MULTI_HOP_PROMPT.format(n=1, chunks_text=chunks_text)

        try:
            response = llm.invoke(prompt)
            return self._parse_questions(response)
        except Exception as e:
            logger.warning(f"Multi-hop LLM failed: {e}")
            return []

    def _invoke_llm(self, llm: Tongyi, prompt_template: str, n: int,
                    parent_context: str, child_context: str) -> List[Dict]:
        """调用 LLM 生成问题"""
        prompt = prompt_template.format(
            n=n, parent_context=parent_context, child_context=child_context
        )
        try:
            response = llm.invoke(prompt)
            return self._parse_questions(response)
        except Exception as e:
            logger.warning(f"LLM failed: {e}")
            return []

    def _build_entry(self, qid: int, q: Dict, child: Dict, parent_id: str) -> Dict:
        """构建单个 QA 条目（simple/complex）

        relevant_chunk_ids 使用子块 ID（Milvus 主键），IR 指标在子块粒度计算。
        """
        question_text = q.get("question", "").strip()
        ground_truth = q.get("ground_truth", "").strip()
        evidence = q.get("evidence", "").strip()
        if not question_text:
            return None

        child_id = child["child_id"]
        child_text = child["child_text"]
        if not ground_truth:
            ground_truth = child_text[:500]
        if not evidence:
            evidence = child_text[:300]

        return {
            "id": f"q_{qid:03d}",
            "question": question_text,
            "difficulty": q.get("difficulty", "simple"),
            "ground_truth": ground_truth,
            "relevant_chunk_ids": [child_id],
            "evidence": {child_id: evidence},
        }

    def _build_multi_hop_entry(self, qid: int, q: Dict, combo: List[Dict]) -> Dict:
        """构建 multi-hop QA 条目

        relevant_chunk_ids 使用子块 ID 列表，IR 指标在子块粒度计算。
        """
        question_text = q.get("question", "").strip()
        ground_truth = q.get("ground_truth", "").strip()
        evidence = q.get("evidence", "").strip()
        if not question_text:
            return None

        child_ids = [item["child"]["child_id"] for item in combo]

        # evidence 可能是字符串或 dict，统一处理
        if isinstance(evidence, str) and evidence:
            evidence_map = {}
            for item in combo:
                evidence_map[item["child"]["child_id"]] = evidence
            evidence = evidence_map
        elif isinstance(evidence, dict):
            pass
        else:
            evidence = {item["child"]["child_id"]: item["child"]["child_text"][:300] for item in combo}

        if not ground_truth:
            ground_truth = " | ".join(item["child"]["child_text"][:200] for item in combo)

        return {
            "id": "q_{:03d}".format(qid),
            "question": question_text,
            "difficulty": "multi-hop",
            "ground_truth": ground_truth,
            "relevant_chunk_ids": child_ids,
            "evidence": evidence,
        }

    @staticmethod
    def _is_code_chunk(text: str) -> bool:
        """判断是否为纯代码 chunk"""
        chinese_ratio = sum(1 for c in text if '\u4e00' <= c <= '\u9fff') / max(len(text), 1)
        lines = text.count('\n') + 1
        return chinese_ratio < 0.02 and lines > 30

    @staticmethod
    def _parse_questions(response: str) -> List[Dict]:
        """解析 LLM 返回的问题 JSON"""
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response)
        if json_match:
            response = json_match.group(1)

        arr_match = re.search(r'\[[\s\S]*\]', response)
        if arr_match:
            response = arr_match.group(0)

        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse JSON. Response prefix: {response[:200]}...")
            return []

        if not isinstance(parsed, list):
            parsed = [parsed] if isinstance(parsed, dict) else []

        result = []
        for item in parsed:
            if isinstance(item, dict) and "question" in item:
                result.append({
                    "question": item["question"],
                    "difficulty": item.get("difficulty", "simple"),
                    "ground_truth": item.get("ground_truth", ""),
                    "evidence": item.get("evidence", ""),
                })
        return result

    # ── 持久化 ───────────────────────────────────────────────

    @staticmethod
    def load(filename: str = "synthetic_qa.json") -> List[Dict[str, Any]]:
        path = os.path.join(DATA_DIR, filename)
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return []

    @staticmethod
    def _save(dataset: List[Dict], filename: str):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(os.path.join(DATA_DIR, filename), "w") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)


def build_eval_dataset(n: int = 50, seed: int = 42) -> List[Dict[str, Any]]:
    """一站式构建评测数据集"""
    builder = EvalDatasetBuilder(seed=seed)
    dataset = builder.load("synthetic_qa.json")
    if len(dataset) >= n and builder._validate(dataset[:n]):
        logger.info(f"Using cached dataset: {len(dataset[:n])} samples")
        random.seed(seed)
        random.shuffle(dataset)
        return dataset[:n]
    return builder.build(n=n)
