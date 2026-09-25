"""评测指标 — 双轨 IR 检索指标 + RAGAS 生成指标 + 分层报告

双轨 IR 判定:
  1. 硬匹配: chunk_id 在 relevant_chunk_ids 中 → confidence=1.0
  2. 软匹配: embedding 相似度 ≥ 0.5 且 LLM 判定包含 evidence → confidence=0.8
  3. 不相关: 以上均不满足 → confidence=0.0
"""

import math
import logging
from typing import List, Dict, Any, Callable, Optional, Tuple
from collections import defaultdict

from langchain_community.llms import Tongyi

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 双轨相关性判定
# ═══════════════════════════════════════════════════════════

SOFT_RELEVANCE_PROMPT = """判断以下检索结果是否包含回答问题所需的信息。

问题：{question}

参考证据：
{evidence}

检索结果：
{chunk_text}

该检索结果是否包含与参考证据一致的信息？只回答 YES 或 NO："""


def _extract_chunk_id(doc) -> str:
    """从检索结果中提取 chunk_id（优先子块 ID）"""
    metadata = doc.get("metadata", {}) if isinstance(doc, dict) else getattr(doc, "metadata", {})
    # 子块 ID（Milvus 主键）
    chunk_id = metadata.get("id", metadata.get("chunk_id", ""))
    if chunk_id:
        return chunk_id
    # 兜底: parent_id 或构造 ID
    pid = metadata.get("parent_id", "")
    if pid:
        return pid
    return f"doc_{metadata.get('doc_id', '')}_chunk_{metadata.get('chunk_index', 0)}"


def _get_chunk_text(doc) -> str:
    if isinstance(doc, dict):
        return doc.get("content", doc.get("page_content", ""))
    return getattr(doc, "page_content", str(doc))


def _compute_embedding_similarity(text1: str, text2: str, embeddings) -> float:
    """计算两段文本的 embedding 余弦相似度"""
    try:
        vecs = embeddings.embed_documents([text1[:1000], text2[:1000]])
        a, b = vecs[0], vecs[1]
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    except Exception as e:
        logger.warning(f"Embedding similarity failed: {e}")
        return 0.0


def judge_relevance(
    question: str,
    chunk_text: str,
    chunk_ids: set,
    relevant_ids: set,
    evidence_map: Dict[str, str],
    judge_llm: Tongyi,
    embeddings=None,
) -> float:
    """双轨相关性判定

    Args:
        chunk_ids: 该检索结果对应的子块 ID 集合（full 模式下 parent 带多个 child_ids）
        relevant_ids: 数据集中标注的相关子块 ID 集合

    Returns:
        1.0 — 硬相关（chunk_ids 与 relevant_ids 有交集）
        0.8 — 软相关（embedding 相似度 ≥ 0.5 且 LLM 判定 YES）
        0.0 — 不相关
    """
    # 硬匹配：任意子块 ID 命中即为硬相关
    if chunk_ids & relevant_ids:
        return 1.0

    # 软匹配：先用 embedding 粗筛
    evidence_texts = [v for k, v in evidence_map.items() if k in relevant_ids]
    if not evidence_texts:
        evidence_texts = list(evidence_map.values())
    if not evidence_texts:
        return 0.0

    evidence_combined = "\n".join(evidence_texts)[:1500]

    if embeddings:
        sim = _compute_embedding_similarity(chunk_text, evidence_combined, embeddings)
        if sim < 0.5:
            return 0.0

    # LLM 精判
    if not chunk_text.strip():
        return 0.0
    try:
        prompt = SOFT_RELEVANCE_PROMPT.format(
            question=question,
            evidence=evidence_combined[:1000],
            chunk_text=chunk_text[:1500],
        )
        response = judge_llm.invoke(prompt).strip().upper()
        return 0.8 if response.startswith("YES") else 0.0
    except Exception as e:
        logger.warning(f"Soft relevance judge failed: {e}")
        return 0.0


# ═══════════════════════════════════════════════════════════
# IR 检索指标（graded 版本）
# ═══════════════════════════════════════════════════════════

def graded_recall_at_k(confidences: List[float], total_relevant: int, k: int) -> float:
    """Graded Recall@K: 命中相关数 / 总相关数"""
    if total_relevant == 0:
        return 0.0
    hits = sum(1 for c in confidences[:k] if c > 0)
    return hits / total_relevant


def graded_precision_at_k(confidences: List[float], k: int) -> float:
    """Graded Precision@K: Top-K 中相关文档占比"""
    top_k = confidences[:k]
    if not top_k:
        return 0.0
    return sum(1 for c in top_k if c > 0) / len(top_k)


def graded_ndcg_at_k(confidences: List[float], k: int) -> float:
    """Graded NDCG@K: 硬相关=1.0, 软相关=0.8"""
    dcg = sum(
        confidences[i] / math.log2(i + 2)
        for i in range(min(k, len(confidences)))
        if confidences[i] > 0
    )
    # 理想排序：所有相关按 confidence 降序
    ideal = sorted(confidences, reverse=True)
    idcg = sum(
        ideal[i] / math.log2(i + 2)
        for i in range(min(k, len(ideal)))
        if ideal[i] > 0
    )
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mrr_from_confidences(confidences: List[float]) -> float:
    """第一个相关文档的倒数排名"""
    for i, c in enumerate(confidences):
        if c > 0:
            return 1.0 / (i + 1)
    return 0.0


def compute_ir_metrics(
    dataset: List[Dict[str, Any]],
    retrieval_func,
    k_values: tuple = (1, 3, 5, 10),
    judge_llm: Tongyi = None,
    embeddings=None,
) -> Dict[str, Any]:
    """双轨 IR 指标，按 difficulty 分层统计"""
    from core.config import config

    max_k = max(k_values)
    if judge_llm is None:
        api_key = config.DASHSCOPE_API_KEY
        judge_llm = Tongyi(model_name="qwen-turbo", api_key=api_key, streaming=False) if api_key else None

    if embeddings is None:
        try:
            from langchain_community.embeddings import DashScopeEmbeddings
            embeddings = DashScopeEmbeddings(
                model="text-embedding-v1",
                dashscope_api_key=config.DASHSCOPE_API_KEY,
            ) if config.DASHSCOPE_API_KEY else None
        except Exception:
            pass

    if judge_llm is None:
        logger.error("DASHSCOPE_API_KEY not set, cannot run IR evaluation")
        return {"ir_metrics": {}, "ir_by_difficulty": {}, "per_query": [], "total_queries": 0}

    # 总体指标收集器
    overall_metrics = defaultdict(list)
    # 按 difficulty 分层收集
    diff_metrics: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))

    per_query = []

    for i, item in enumerate(dataset):
        question = item.get("question", "")
        difficulty = item.get("difficulty", "unknown")
        relevant_ids = set(item.get("relevant_chunk_ids", []))
        evidence_map = item.get("evidence", {})
        if not question:
            continue

        try:
            retrieved = retrieval_func(question, top_k=max_k)
            retrieved_ids = [_extract_chunk_id(d) for d in retrieved]

            # 双轨判定每个检索结果
            confidences = []
            for doc in retrieved:
                chunk_text = _get_chunk_text(doc)
                # 提取该 doc 对应的所有子块 ID（full 模式下 parent 带 child_ids）
                metadata = doc.get("metadata", {}) if isinstance(doc, dict) else getattr(doc, "metadata", {})
                child_ids = set(metadata.get("child_ids", []))
                if not child_ids:
                    child_ids = {_extract_chunk_id(doc)}
                conf = judge_relevance(
                    question, chunk_text, child_ids,
                    relevant_ids, evidence_map,
                    judge_llm, embeddings,
                )
                confidences.append(conf)

            hard_hits = sum(1 for c in confidences if c >= 1.0)
            soft_hits = sum(1 for c in confidences if 0 < c < 1.0)

            # 计算各 K 值指标
            query_metrics = {
                "question": question[:150],
                "difficulty": difficulty,
                "retrieved_ids": retrieved_ids[:max_k],
                "confidences": confidences[:max_k],
                "hard_hits": hard_hits,
                "soft_hits": soft_hits,
                "total_relevant": len(relevant_ids),
            }

            for k in k_values:
                r = graded_recall_at_k(confidences, len(relevant_ids), k)
                p = graded_precision_at_k(confidences, k)
                n = graded_ndcg_at_k(confidences, k)
                query_metrics[f"recall@{k}"] = r
                query_metrics[f"precision@{k}"] = p
                query_metrics[f"ndcg@{k}"] = n
                overall_metrics[f"recall@{k}"].append(r)
                overall_metrics[f"precision@{k}"].append(p)
                overall_metrics[f"ndcg@{k}"].append(n)
                diff_metrics[difficulty][f"recall@{k}"].append(r)
                diff_metrics[difficulty][f"precision@{k}"].append(p)
                diff_metrics[difficulty][f"ndcg@{k}"].append(n)

            mrr_val = mrr_from_confidences(confidences)
            query_metrics["mrr"] = mrr_val
            overall_metrics["mrr"].append(mrr_val)
            diff_metrics[difficulty]["mrr"].append(mrr_val)

            per_query.append(query_metrics)
            logger.info(
                f"[{i + 1}/{len(dataset)}] [{difficulty}] "
                f"hard={hard_hits} soft={soft_hits} "
                f"for: {question[:50]}..."
            )

        except Exception as e:
            logger.warning(f"[{i + 1}] Retrieval failed for '{question[:30]}...': {e}")

    # 汇总
    ir_overall = {name: sum(vals) / len(vals) if vals else 0.0 for name, vals in overall_metrics.items()}
    ir_by_diff = {}
    for diff, metrics_dict in diff_metrics.items():
        ir_by_diff[diff] = {
            "count": len(next(iter(metrics_dict.values()), [])),
            **{name: sum(vals) / len(vals) if vals else 0.0 for name, vals in metrics_dict.items()},
        }

    return {
        "ir_metrics": ir_overall,
        "ir_by_difficulty": ir_by_diff,
        "per_query": per_query,
        "total_queries": len(per_query),
    }


# ═══════════════════════════════════════════════════════════
# RAGAS 生成指标
# ═══════════════════════════════════════════════════════════

def compute_ragas_metrics(
    dataset: List[Dict[str, Any]],
    retrieval_func,
    generation_func,
) -> Dict[str, Any]:
    """对每条数据跑检索+生成，用 RAGAS 计算 faithfulness 等

    RAGAS 0.4.x 的每个 metric 需要显式传 LLM（默认走 OpenAI），这里注入 DashScope。
    ground_truth 现为标准答案而非 chunk 原文，评测更准确。
    """
    try:
        from ragas import evaluate, EvaluationDataset, SingleTurnSample
        from ragas.metrics import Faithfulness, ContextPrecision, ContextRecall, AnswerRelevancy
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_community.embeddings import DashScopeEmbeddings
    except ImportError as e:
        logger.warning(f"ragas not available: {e}")
        return {"error": f"ragas not available: {e}", "per_query": []}

    from core.config import config

    ragas_llm = LangchainLLMWrapper(
        Tongyi(model_name="qwen-max", api_key=config.DASHSCOPE_API_KEY, streaming=False)
    ) if config.DASHSCOPE_API_KEY else None

    ragas_embeddings = LangchainEmbeddingsWrapper(
        DashScopeEmbeddings(model="text-embedding-v3", dashscope_api_key=config.DASHSCOPE_API_KEY)
    ) if config.DASHSCOPE_API_KEY else None

    metrics_instances = [
        Faithfulness(llm=ragas_llm),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
    ]

    samples = []
    retrieval_errors = 0
    generation_errors = 0

    for i, item in enumerate(dataset):
        question = item.get("question", "")
        ground_truth = item.get("ground_truth", "")

        try:
            retrieved = retrieval_func(question, top_k=5)
            contexts = []
            for doc in retrieved:
                if isinstance(doc, dict):
                    contexts.append(doc.get("content", doc.get("page_content", "")))
                else:
                    contexts.append(getattr(doc, "page_content", str(doc)))

            if not contexts:
                logger.warning(f"[{i + 1}/{len(dataset)}] Empty retrieval for: {question[:60]}...")
                retrieval_errors += 1
                continue

            try:
                answer = generation_func(question, contexts)
            except Exception as e:
                logger.warning(f"[{i + 1}/{len(dataset)}] Generation failed: {e}")
                generation_errors += 1
                continue

            samples.append(SingleTurnSample(
                user_input=question,
                response=answer,
                reference=ground_truth,
                retrieved_contexts=contexts,
            ))
            logger.info(f"[{i + 1}/{len(dataset)}] RAGAS sample: {question[:50]}...")

        except Exception as e:
            logger.warning(f"[{i + 1}/{len(dataset)}] Failed: {e}")
            retrieval_errors += 1

    if retrieval_errors > 0 or generation_errors > 0:
        logger.warning(
            f"RAGAS sample building: {len(samples)} ok, "
            f"{retrieval_errors} retrieval errs, {generation_errors} generation errs"
        )

    if not samples:
        return {"error": "No valid samples", "per_query": []}

    try:
        eval_dataset = EvaluationDataset(samples=samples)
        result = evaluate(eval_dataset, metrics=metrics_instances)
        df = result.to_pandas()
        metric_cols = [c for c in df.columns if c not in (
            "user_input", "retrieved_contexts", "response", "reference")]
        report = {}
        for col in metric_cols:
            vals = df[col].tolist()
            report[col] = [float(v) if v is not None else 0.0 for v in vals]

        avg_metrics = {}
        for key, val in report.items():
            if len(val) > 0:
                avg_metrics[key] = sum(val) / len(val)

        per_query = []
        for i, sample in enumerate(samples):
            entry = {
                "question": sample.user_input[:150],
                "response": sample.response[:500] if sample.response else "",
                "reference": sample.reference[:500] if sample.reference else "",
                "retrieved_contexts": [
                    ctx[:300] for ctx in (sample.retrieved_contexts or [])
                ],
            }
            for key, vals in report.items():
                if isinstance(vals, list) and i < len(vals):
                    entry[key] = vals[i]
            per_query.append(entry)

        return {
            "ragas_metrics": avg_metrics,
            "per_query": per_query,
            "total_queries": len(per_query),
        }
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        return {"error": str(e), "per_query": []}


# ═══════════════════════════════════════════════════════════
# 便捷包装 — 直接对接项目组件
# ═══════════════════════════════════════════════════════════

def make_retrieval_func(mode: str = "full"):
    """模式: full(全优化) / baseline(纯Dense+扁平子块)"""
    hybrid = mode == "full"
    rerank = mode == "full"
    rewrite = mode == "full"
    skip_parent = mode == "baseline"

    def _retrieve(question: str, top_k: int = 10) -> List[Dict]:
        from service.retrieval import RetrievalAgent
        from core.vector_store import vector_store
        agent = RetrievalAgent()

        if mode == "full":
            result = agent.retrieve(
                query=question, use_rewrite=True, use_rerank=True,
                use_hybrid=True, top_k=top_k, similarity_threshold=0.5,
            )
            docs = result.reranked_documents
            return [
                {"content": d.get("content", ""), "metadata": d.get("metadata", {})}
                if isinstance(d, dict) else {"content": d.page_content, "metadata": d.metadata}
                for d in docs
            ]

        docs = vector_store.search(
            query=question, k=top_k,
            use_rerank=False, hybrid=False,
            skip_parent_fetch=True,
        )
        return [
            {"content": d.page_content, "metadata": d.metadata}
            for d in docs
        ]
    return _retrieve


def project_retrieval_func(question: str, top_k: int = 10) -> List[Dict]:
    return make_retrieval_func("full")(question, top_k)


def project_generation_func(question: str, contexts: List[str]) -> str:
    """直接调用项目的 LLMService 生成回答"""
    from core.llm import LLMService
    from langchain_core.documents import Document
    llm = LLMService()
    docs = [Document(page_content=c) for c in contexts if c]
    return llm.get_answer(question, docs, conversation_context="")


def run_full_eval(dataset: List[Dict[str, Any]], k_values: tuple = (1, 3, 5, 10),
                  skip_ragas: bool = False, skip_ir: bool = False,
                  retrieval_func=None) -> Dict[str, Any]:
    """一站式评测：RAGAS 指标 + 双轨 IR 指标 + 分层报告"""
    retrieval_func = retrieval_func or project_retrieval_func
    logger.info(f"Running full eval on {len(dataset)} queries...")

    # IR 指标
    ir_result = {}
    if not skip_ir:
        ir_result = compute_ir_metrics(dataset, retrieval_func, k_values=k_values)
        if ir_result.get("ir_by_difficulty"):
            logger.info(f"IR by difficulty: {list(ir_result['ir_by_difficulty'].keys())}")

    # RAGAS 指标
    ragas_result = {"error": "", "ragas_metrics": {}, "per_query": []}
    if not skip_ragas:
        ragas_result = compute_ragas_metrics(dataset, retrieval_func, project_generation_func)
        if ragas_result.get("error"):
            raise RuntimeError(f"RAGAS evaluation failed: {ragas_result['error']}")

    return {
        "ir_metrics": ir_result.get("ir_metrics", {}),
        "ir_by_difficulty": ir_result.get("ir_by_difficulty", {}),
        "ir_skipped": ir_result.get("skipped_queries", 0),
        "ragas_metrics": ragas_result.get("ragas_metrics", {}),
        "ragas_error": ragas_result.get("error", ""),
        "total_queries": len(dataset),
        "ir_per_query": ir_result.get("per_query", []),
        "ragas_per_query": ragas_result.get("per_query", []),
    }
