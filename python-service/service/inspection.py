from typing import Dict, Any, Optional, Generator, List
from core.mysql_client import mysql_client
import logging
import json

logger = logging.getLogger(__name__)


class InspectionAgent:
    """知识巡检Agent - 专门处理知识库质量检查的工作流"""

    def __init__(self):
        self.inspection_types = {
            "duplicate": "重复文档检测",
            "low_quality": "低质量片段检测",
            "stale": "过期知识检测",
            "unpopular": "无人访问文档检测",
        }
        self._llm_service = None

    @property
    def llm_service(self):
        """延迟加载 LLM 服务"""
        if self._llm_service is None:
            try:
                from core.llm import LLMService
                self._llm_service = LLMService()
            except Exception as e:
                logger.warning(f"[InspectionAgent] LLM service unavailable: {e}")
                self._llm_service = False
        return self._llm_service if self._llm_service is not False else None

    def _llm_analyze(self, prompt: str, fallback_answer: str) -> str:
        """用 LLM 生成巡检分析，失败时降级到模板"""
        try:
            llm = self.llm_service
            if llm:
                result = llm.generate(prompt)
                if result and result.strip():
                    return result.strip()
        except Exception as e:
            logger.warning(f"[InspectionAgent] LLM analysis failed, using fallback: {e}")
        return fallback_answer

    def inspect(self, inspection_type: str, conversation_id: Optional[str] = None,
               user_id: Optional[str] = None, context: str = "",
               **kwargs) -> Dict[str, Any]:
        """
        执行知识巡检

        Args:
            inspection_type: 巡检类型 (duplicate/low_quality/stale/unpopular)
            conversation_id: 会话ID
            user_id: 用户ID
            context: 对话上下文
            **kwargs: 其他参数

        Returns:
            包含巡检结果的字典
        """
        logger.info(f"[InspectionAgent] Processing inspection: {inspection_type}")

        try:
            if inspection_type == "duplicate":
                return self._check_duplicate_chunks()

            elif inspection_type == "low_quality":
                return self._check_low_quality_chunks()

            elif inspection_type == "stale":
                return self._check_stale_knowledge()

            elif inspection_type == "unpopular":
                return self._check_unpopular_docs()

            else:
                return self._run_full_inspection()

        except Exception as e:
            logger.error(f"[InspectionAgent] Inspection error: {str(e)}")
            return {
                "answer": f"执行巡检时出错：{str(e)}",
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "error": True
            }

    def inspect_stream(self, inspection_type: str, conversation_id: Optional[str] = None,
                      user_id: Optional[str] = None, context: str = "",
                      **kwargs) -> Generator[str, None, None]:
        """
        流式执行知识巡检

        Args:
            inspection_type: 巡检类型
            conversation_id: 会话ID
            user_id: 用户ID
            context: 对话上下文
            **kwargs: 其他参数

        Yields:
            JSON格式的事件流
        """
        logger.info(f"[InspectionAgent] Stream inspection: {inspection_type}")

        try:
            result = self.inspect(inspection_type, conversation_id, user_id, context, **kwargs)
            answer = result.get("answer", "")

            yield json.dumps({
                "type": "inspection_started",
                "inspection_type": inspection_type
            })

            for char in answer:
                yield json.dumps({
                    "type": "token",
                    "content": char
                })

            yield json.dumps({
                "type": "end",
                "content": result
            })
        except Exception as e:
            logger.error(f"[InspectionAgent] Stream error: {str(e)}")
            yield json.dumps({
                "type": "error",
                "content": str(e)
            })

    def _check_duplicate_chunks(self, similarity_threshold: float = 0.90) -> Dict[str, Any]:
        """基于语义相似度检测重复 chunk

        对所有 chunk 做 embedding，计算两两余弦相似度，
        超过阈值的判定为重复，再聚合到文档维度展示。
        """
        try:
            import numpy as np

            # 查询所有 chunk
            chunks_query = """
                SELECT id, doc_id, chunk_text, chunk_index
                FROM knowledge_chunk
                WHERE chunk_text IS NOT NULL AND TRIM(chunk_text) != ''
                ORDER BY doc_id, chunk_index
            """
            chunks = mysql_client.fetch_all(chunks_query) or []

            if len(chunks) < 2:
                return {
                    "answer": "✅ 重复检测完成\n\n知识片段数量不足，无需检测重复。",
                    "sources": [], "has_sources": False,
                    "task_type": "knowledge_inspection",
                    "inspection_type": "duplicate",
                    "data": {"duplicates": [], "count": 0}
                }

            # 查询文档名映射
            doc_ids = list({c["doc_id"] for c in chunks})
            placeholders = ",".join(["%s"] * len(doc_ids))
            docs_query = f"SELECT id, doc_name FROM knowledge_doc WHERE id IN ({placeholders})"
            docs = mysql_client.fetch_all(docs_query, doc_ids) or []
            doc_name_map = {d["id"]: d.get("doc_name", "") for d in docs}

            texts = [c["chunk_text"] for c in chunks]

            # 获取 embeddings
            try:
                from core.vector_store import vector_store_manager
                embeddings = vector_store_manager.embeddings
            except Exception as e:
                logger.warning(f"无法获取 embeddings: {e}")
                return {
                    "answer": "重复检测失败：无法获取 embedding 模型。",
                    "sources": [], "has_sources": False,
                    "task_type": "knowledge_inspection", "inspection_type": "duplicate",
                    "error": True
                }

            vectors = embeddings.embed_documents(texts)
            vec_matrix = np.array(vectors, dtype=np.float32)

            # 归一化 + 余弦相似度矩阵
            norms = np.linalg.norm(vec_matrix, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            normed = vec_matrix / norms
            sim_matrix = np.dot(normed, normed.T)

            # 找出相似度 ≥ 阈值的 chunk 对（排除同文档自身）
            duplicate_chunks = []
            n = len(chunks)
            for i in range(n):
                for j in range(i + 1, n):
                    if chunks[i]["doc_id"] == chunks[j]["doc_id"]:
                        continue  # 跳过同文档内的 chunk
                    sim = float(sim_matrix[i, j])
                    if sim >= similarity_threshold:
                        duplicate_chunks.append({
                            "chunk1_id": chunks[i]["id"],
                            "chunk1_doc": doc_name_map.get(chunks[i]["doc_id"], ""),
                            "chunk1_preview": texts[i][:80],
                            "chunk2_id": chunks[j]["id"],
                            "chunk2_doc": doc_name_map.get(chunks[j]["doc_id"], ""),
                            "chunk2_preview": texts[j][:80],
                            "similarity": round(sim, 4),
                        })

            duplicate_chunks.sort(key=lambda x: x["similarity"], reverse=True)

            # 聚合到文档维度
            doc_pairs = {}
            for dup in duplicate_chunks:
                key = tuple(sorted([dup["chunk1_doc"], dup["chunk2_doc"]]))
                if key not in doc_pairs:
                    doc_pairs[key] = {"doc1": key[0], "doc2": key[1], "chunk_pairs": 0, "max_similarity": 0}
                doc_pairs[key]["chunk_pairs"] += 1
                doc_pairs[key]["max_similarity"] = max(doc_pairs[key]["max_similarity"], dup["similarity"])

            doc_pair_list = sorted(doc_pairs.values(), key=lambda x: x["chunk_pairs"], reverse=True)

            if not duplicate_chunks:
                return {
                    "answer": "✅ 重复检测完成\n\n未发现语义相似的重复知识片段。",
                    "sources": [], "has_sources": False,
                    "task_type": "knowledge_inspection",
                    "inspection_type": "duplicate",
                    "data": {"duplicates": [], "count": 0}
                }

            fallback_answer = f"⚠️ 发现 {len(duplicate_chunks)} 对重复知识片段（相似度 ≥ {similarity_threshold}），涉及 {len(doc_pair_list)} 对文档：\n\n"
            for i, pair in enumerate(doc_pair_list[:5], 1):
                fallback_answer += f"{i}. 《{pair['doc1']}》 与 《{pair['doc2']}》：{pair['chunk_pairs']} 对重复片段（最高相似度: {pair['max_similarity']}）\n"
            if len(doc_pair_list) > 5:
                fallback_answer += f"\n... 还有 {len(doc_pair_list) - 5} 对文档未显示"
            fallback_answer += "\n\n建议：请管理员核实这些文档是否真的重复，决定是否合并或删除。"

            prompt = f"""你是知识库巡检专家。以下是基于语义相似度检测到的重复知识片段（chunk 相似度 ≥ {similarity_threshold}）：

重复片段总数：{len(duplicate_chunks)} 对，涉及 {len(doc_pair_list)} 对文档。
文档维度汇总：
{json.dumps(doc_pair_list[:10], ensure_ascii=False)}

请生成一份简洁的重复知识巡检报告，包含：
1. 重复片段总数和涉及的文档对
2. 重复片段可能造成的问题（检索冗余、答案矛盾等）
3. 具体的处理建议（合并文档/删除重复片段/保留）

直接给出报告内容，不要添加任何说明性开头。"""

            answer = self._llm_analyze(prompt, fallback_answer)

            return {
                "answer": answer,
                "sources": [], "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "duplicate",
                "data": {
                    "duplicate_chunks": duplicate_chunks[:50],
                    "doc_pairs": doc_pair_list,
                    "chunk_count": len(duplicate_chunks),
                    "doc_pair_count": len(doc_pair_list),
                }
            }
        except Exception as e:
            logger.error(f"[InspectionAgent] Duplicate check error: {str(e)}")
            return {
                "answer": "重复检测失败，请稍后重试。",
                "sources": [], "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "duplicate",
                "error": True
            }

    def _check_low_quality_chunks(self) -> Dict[str, Any]:
        """检测低质量知识片段"""
        try:
            # 查询低质量片段（过短 <50、过长 >5000、空内容）
            query = """
                SELECT id, doc_id, chunk_text, LENGTH(chunk_text) as content_length
                FROM knowledge_chunk
                WHERE LENGTH(chunk_text) < 50
                   OR LENGTH(chunk_text) > 5000
                   OR chunk_text IS NULL
                   OR TRIM(chunk_text) = ''
                ORDER BY content_length ASC
            """
            low_quality = mysql_client.fetch_all(query) or []

            if not low_quality:
                return {
                    "answer": "✅ 低质量片段检测完成\n\n未发现明显的低质量知识片段，所有片段长度都在合理范围内。",
                    "sources": [],
                    "has_sources": False,
                    "task_type": "knowledge_inspection",
                    "inspection_type": "low_quality",
                    "data": {"low_quality_chunks": [], "count": 0}
                }

            chunk_list = []
            for chunk in low_quality:
                chunk_list.append({
                    "chunk_id": chunk.get("id"),
                    "doc_id": chunk.get("doc_id"),
                    "content_length": chunk.get("content_length"),
                })

            too_short = sum(1 for c in chunk_list if c["content_length"] < 50)
            too_long = sum(1 for c in chunk_list if c["content_length"] > 5000)

            fallback_answer = f"""⚠️ 发现 {len(low_quality)} 个可能低质量的知识片段：

📊 统计：
- 内容过短（<50字）：{too_short} 个
- 内容过长（>5000字）：{too_long} 个

"""
            for i, chunk in enumerate(chunk_list[:5], 1):
                if chunk["content_length"] < 50:
                    fallback_answer += f"{i}. 片段ID {chunk['chunk_id']}：内容过短（{chunk['content_length']}字）\n"
                else:
                    fallback_answer += f"{i}. 片段ID {chunk['chunk_id']}：内容过长（{chunk['content_length']}字）\n"
            if len(chunk_list) > 5:
                fallback_answer += f"\n... 还有 {len(chunk_list) - 5} 个片段未显示"
            fallback_answer += "\n\n建议：请管理员审核这些片段，过短的考虑合并，过长的考虑拆分。"

            prompt = f"""你是知识库巡检专家。以下是 SQL 检测到的低质量知识片段（内容过短<50字 或 过长>5000字）：

{json.dumps(chunk_list, ensure_ascii=False)}

其中过短 {too_short} 个、过长 {too_long} 个。请生成一份简洁的低质量片段巡检报告，包含：
1. 低质量片段统计
2. 低质量片段对检索效果的影响
3. 具体的处理建议（合并/拆分）

直接给出报告内容，不要添加任何说明性开头。"""

            answer = self._llm_analyze(prompt, fallback_answer)

            return {
                "answer": answer,
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "low_quality",
                "data": {"low_quality_chunks": chunk_list, "count": len(chunk_list)}
            }
        except Exception as e:
            logger.error(f"[InspectionAgent] Low quality check error: {str(e)}")
            return {
                "answer": "低质量片段检测失败，请稍后重试。",
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "low_quality",
                "error": True
            }

    def _check_stale_knowledge(self) -> Dict[str, Any]:
        """检测过期知识"""
        try:
            # 查询30天以上未更新的文档
            query = """
                SELECT id, doc_name as title, create_time as updated_at, create_time as created_at
                FROM knowledge_doc
                WHERE status = 'COMPLETED'
                  AND create_time < DATE_SUB(NOW(), INTERVAL 30 DAY)
                ORDER BY create_time ASC
                LIMIT 20
            """
            stale_docs = mysql_client.fetch_all(query) or []

            if not stale_docs:
                return {
                    "answer": "✅ 过期知识检测完成\n\n所有文档都在30天内更新过，知识库内容较为新鲜。",
                    "sources": [],
                    "has_sources": False,
                    "task_type": "knowledge_inspection",
                    "inspection_type": "stale",
                    "data": {"stale_docs": [], "count": 0}
                }

            doc_list = []
            for doc in stale_docs:
                doc_list.append({
                    "doc_id": doc.get("id"),
                    "title": doc.get("title"),
                    "updated_at": str(doc.get("updated_at")),
                })

            fallback_answer = f"""⚠️ 发现 {len(stale_docs)} 个可能过期的知识文档（30天以上未更新）：

"""
            for i, doc in enumerate(doc_list[:5], 1):
                fallback_answer += f"{i}. 《{doc['title']}》 - 最后更新：{doc['updated_at']}\n"
            if len(doc_list) > 5:
                fallback_answer += f"\n... 还有 {len(doc_list) - 5} 个文档未显示"
            fallback_answer += "\n\n建议：请管理员审核这些文档，确认内容是否仍然有效，必要时进行更新。"

            prompt = f"""你是知识库巡检专家。以下是 SQL 检测到的过期知识文档（30天以上未更新）：

{json.dumps(doc_list, ensure_ascii=False)}

请生成一份简洁的过期知识巡检报告，包含：
1. 过期文档总数和清单
2. 过期知识可能造成的风险
3. 具体的处理建议（更新/归档/删除）

直接给出报告内容，不要添加任何说明性开头。"""

            answer = self._llm_analyze(prompt, fallback_answer)

            return {
                "answer": answer,
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "stale",
                "data": {"stale_docs": doc_list, "count": len(doc_list)}
            }
        except Exception as e:
            logger.error(f"[InspectionAgent] Stale knowledge check error: {str(e)}")
            return {
                "answer": "过期知识检测失败，请稍后重试。",
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "stale",
                "error": True
            }

    def _check_unpopular_docs(self) -> Dict[str, Any]:
        """检测无人访问的文档"""
        try:
            # 查询近7天无人访问的文档
            query = """
                SELECT d.id, d.doc_name as title, d.create_time as created_at,
                       (SELECT COUNT(*) FROM doc_view_log WHERE doc_id = d.id) as view_count
                FROM knowledge_doc d
                WHERE d.status = 'COMPLETED'
                  AND d.create_time < DATE_SUB(NOW(), INTERVAL 7 DAY)
                HAVING view_count = 0
                ORDER BY d.create_time ASC
                LIMIT 20
            """
            unpopular = mysql_client.fetch_all(query) or []

            if not unpopular:
                return {
                    "answer": "✅ 无人访问文档检测完成\n\n所有文档在近7天内都有访问记录，知识库使用率良好。",
                    "sources": [],
                    "has_sources": False,
                    "task_type": "knowledge_inspection",
                    "inspection_type": "unpopular",
                    "data": {"unpopular_docs": [], "count": 0}
                }

            doc_list = []
            for doc in unpopular:
                doc_list.append({
                    "doc_id": doc.get("id"),
                    "title": doc.get("title"),
                    "created_at": str(doc.get("created_at")),
                    "view_count": doc.get("view_count", 0),
                })

            fallback_answer = f"""⚠️ 发现 {len(unpopular)} 个近7天无人访问的文档：

"""
            for i, doc in enumerate(doc_list[:5], 1):
                fallback_answer += f"{i}. 《{doc['title']}》 - 创建于：{doc['created_at']}\n"
            if len(doc_list) > 5:
                fallback_answer += f"\n... 还有 {len(doc_list) - 5} 个文档未显示"
            fallback_answer += "\n\n建议：请管理员审核这些文档，确认是否需要更新内容或从知识库移除。"

            prompt = f"""你是知识库巡检专家。以下是 SQL 检测到的近7天无人访问的文档：

{json.dumps(doc_list, ensure_ascii=False)}

请生成一份简洁的冷门文档巡检报告，包含：
1. 无人访问文档总数和清单
2. 这些文档无人访问可能的原因
3. 具体的处理建议（更新内容/优化标题/移除）

直接给出报告内容，不要添加任何说明性开头。"""

            answer = self._llm_analyze(prompt, fallback_answer)

            return {
                "answer": answer,
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "unpopular",
                "data": {"unpopular_docs": doc_list, "count": len(doc_list)}
            }
        except Exception as e:
            logger.error(f"[InspectionAgent] Unpopular docs check error: {str(e)}")
            return {
                "answer": "无人访问文档检测失败，请稍后重试。",
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "unpopular",
                "error": True
            }

    def _run_full_inspection(self) -> Dict[str, Any]:
        """执行完整巡检"""
        try:
            # 获取各项巡检结果
            duplicate_result = self._check_duplicate_chunks()
            low_quality_result = self._check_low_quality_chunks()
            stale_result = self._check_stale_knowledge()
            unpopular_result = self._check_unpopular_docs()

            # 汇总问题数量
            summary_data = {
                "duplicate_count": duplicate_result.get("data", {}).get("count", 0),
                "low_quality_count": low_quality_result.get("data", {}).get("count", 0),
                "stale_count": stale_result.get("data", {}).get("count", 0),
                "unpopular_count": unpopular_result.get("data", {}).get("count", 0),
            }
            total_issues = sum(summary_data.values())

            fallback_answer = f"""🔍 知识库完整巡检报告

━━━━━━━━━━━━━━━━━━

📋 巡检项目概览：

1️⃣ 重复文档检测：{summary_data['duplicate_count']} 个问题
2️⃣ 低质量片段检测：{summary_data['low_quality_count']} 个问题
3️⃣ 过期知识检测：{summary_data['stale_count']} 个问题
4️⃣ 无人访问文档：{summary_data['unpopular_count']} 个问题

━━━━━━━━━━━━━━━━━━

📊 问题总计：{total_issues} 个
"""

            if total_issues == 0:
                fallback_answer += "🎉 恭喜！知识库质量良好，未发现明显问题。"
            else:
                fallback_answer += "⚠️ 建议及时处理以上问题，以保持知识库质量。"

            prompt = f"""你是知识库巡检专家。以下是知识库巡检的汇总统计：

{json.dumps(summary_data, ensure_ascii=False)}

问题总计 {total_issues} 个。请生成一份综合的知识库巡检报告，包含：
1. 各类问题的统计概览
2. 最严重的问题类型分析
3. 按优先级排序的处理建议

直接给出报告内容，不要添加任何说明性开头。"""

            answer = self._llm_analyze(prompt, fallback_answer)

            return {
                "answer": answer,
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "full",
                "data": {**summary_data, "total_issues": total_issues}
            }
        except Exception as e:
            logger.error(f"[InspectionAgent] Full inspection error: {str(e)}")
            return {
                "answer": f"完整巡检失败：{str(e)}",
                "sources": [],
                "has_sources": False,
                "task_type": "knowledge_inspection",
                "inspection_type": "full",
                "error": True
            }

    def get_inspection_summary(self) -> Dict[str, Any]:
        """获取巡检摘要（不执行详细检测）"""
        return {
            "available_inspections": self.inspection_types,
            "usage": {
                "duplicate": "基于 chunk 语义相似度检测重复知识片段",
                "low_quality": "检测内容过短或过长的片段",
                "stale": "检测30天以上未更新的文档",
                "unpopular": "检测7天内无人访问的文档",
                "full": "执行完整巡检（包含以上四项）"
            }
        }
