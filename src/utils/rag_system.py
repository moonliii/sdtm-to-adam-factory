import os
import re
import time
import zipfile
import json
from html import unescape
from typing import List, Optional

try:
    import faiss
except Exception:  # pragma: no cover - optional runtime dependency
    faiss = None
import fitz  # PyMuPDF
import numpy as np
import pandas as pd

# 从其他工具模块和配置文件中导入所需的内容
from .llm_handler import get_qwen_client
from config import FAISS_INDEX_PATH, EMBEDDING_MODEL_NAME
from src.utils.demo_mode import is_demo_mode

class RAGSystem:
    """
    负责处理非结构化文档（SAP.pdf）的检索增强生成（RAG）系统。
    它将PDF分块，使用外部API生成向量，并构建一个本地的FAISS索引以供快速检索。
    """
    def __init__(self, index_path: Optional[str] = None):
        """
        初始化RAG系统，创建API客户端并设置参数。
        """
        print("Initializing RAG system...")
        self.demo_mode = is_demo_mode()
        self.client = None
        if not self.demo_mode:
            try:
                self.client = get_qwen_client()
            except Exception as e:
                # 允许在未配置 DashScope embedding 时回退为词法检索，
                # 便于仅使用 OpenRouter/GPT 系列模型进行端到端实验。
                print(f"[WARN] DashScope embedding 未就绪，回退为词法检索RAG: {e}")
                self.demo_mode = True
                self.client = None
        self.embedding_model_name = EMBEDDING_MODEL_NAME
        # 根据通义千问embedding模型的API限制，设置批处理大小
        self.batch_size_limit = 10
        self.index = None
        self.documents = []
        self.index_path = index_path or FAISS_INDEX_PATH
        self.docs_path = self.index_path + ".pkl"
        self.meta_path = self.index_path + ".meta.json"
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        print("✅ RAG system initialized.")

    @staticmethod
    def _get_source_signature(file_path: str) -> dict:
        try:
            stat = os.stat(file_path)
            return {
                "path": os.path.abspath(file_path),
                "size": int(stat.st_size),
                "mtime": int(stat.st_mtime),
            }
        except Exception:
            return {"path": os.path.abspath(file_path), "size": -1, "mtime": -1}

    @staticmethod
    def _dedupe_documents(docs: List[str]) -> List[str]:
        seen = set()
        deduped = []
        for d in docs:
            key = " ".join((d or "").split())
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(key)
        return deduped

    def _get_embeddings_in_batches(self, texts: List[str]) -> List[List[float]]:
        """
        通过批处理方式，为一系列文本获取嵌入向量，以遵循API的并发限制。
        
        Args:
            texts: 需要进行向量化的文本块列表。

        Returns:
            一个包含所有文本块对应向量的列表。
        """
        if self.client is None:
            return []

        all_embeddings = []
        total_batches = (len(texts) + self.batch_size_limit - 1) // self.batch_size_limit
        start_time = time.perf_counter()
        for i in range(0, len(texts), self.batch_size_limit):
            batch_texts = texts[i:i + self.batch_size_limit]
            # 预清洗，确保满足 embedding 接口长度范围 [1, 8192]
            cleaned_batch = []
            for text in batch_texts:
                cleaned = str(text or "").replace("\x00", " ").replace("\n", " ").strip()
                if not cleaned:
                    cleaned = "N/A"
                # 留出少量安全边界，避免边界值触发服务端校验误差
                if len(cleaned) > 8000:
                    cleaned = cleaned[:8000]
                cleaned_batch.append(cleaned)
            batch_texts = cleaned_batch
            
            try:
                response = self.client.embeddings.create(input=batch_texts, model=self.embedding_model_name)
                batch_embeddings = [embedding.embedding for embedding in response.data]
                all_embeddings.extend(batch_embeddings)
                # 在两次API调用之间稍作停顿，是一种良好的实践，可以避免触发速率限制
                time.sleep(0.1)

                batch_idx = i // self.batch_size_limit + 1
                if batch_idx == 1 or batch_idx % 20 == 0 or batch_idx == total_batches:
                    elapsed = time.perf_counter() - start_time
                    avg = elapsed / batch_idx if batch_idx else 0
                    eta = max(0.0, avg * (total_batches - batch_idx))
                    print(
                        f"Embedding progress: {batch_idx}/{total_batches} batches "
                        f"({batch_idx / max(1, total_batches):.1%}), ETA ~ {eta:.1f}s"
                    )
            except Exception as e:
                print(f"Error getting embeddings for batch {i // self.batch_size_limit}: {e}")
                # 如果一个批次失败，可以用零向量填充，以保持维度一致性
                # 注意：这需要获取向量维度，可以在第一次成功调用后获取
                if all_embeddings:
                    dim = len(all_embeddings[0])
                    all_embeddings.extend([np.zeros(dim).tolist()] * len(batch_texts))

        return all_embeddings

    def _parse_pdf(self, file_path: str) -> List[str]:
        """
        解析PDF文件，并将其按段落（文本块）进行分块。
        
        Args:
            file_path: PDF文件的路径。

        Returns:
            一个包含所有有效文本块的字符串列表。
        """
        doc = fitz.open(file_path)
        docs = []
        for page in doc:
            blocks = page.get_text("blocks")
            for block in blocks:
                text = block[4].replace('\n', ' ').strip()
                # 过滤掉过短的、可能无意义的文本块
                if len(text) > 50:
                    docs.extend(self._chunk_long_text(text, max_chars=1000))
        return docs

    @staticmethod
    def _chunk_long_text(text: str, max_chars: int = 1000) -> List[str]:
        """将长文本切块，避免超长段落影响检索精度。"""
        normalized = " ".join((text or "").split())
        if not normalized:
            return []

        sentences = re.split(r"(?<=[。！？.!?])\s+", normalized)
        chunks: List[str] = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            # 单句过长时做硬切分，避免无标点文本突破接口上限。
            while len(sent) > max_chars:
                head = sent[:max_chars].strip()
                if head:
                    if current:
                        chunks.append(current)
                        current = ""
                    chunks.append(head)
                sent = sent[max_chars:].strip()
                if not sent:
                    break
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= max_chars:
                current = f"{current} {sent}".strip()
                continue
            if current:
                chunks.append(current)
            current = sent
        if current:
            chunks.append(current)
        return [c for c in chunks if len(c) > 50]

    def _parse_docx(self, file_path: str) -> List[str]:
        """解析.docx文本（不依赖额外三方库）。"""
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                xml_bytes = zf.read("word/document.xml")
        except Exception as e:
            print(f"Warning: 解析DOCX失败({file_path}): {e}")
            return []

        xml_text = xml_bytes.decode("utf-8", errors="ignore")
        # 按段落切分，提取<w:t>内容。
        paragraph_blocks = re.split(r"</w:p>", xml_text)
        paragraphs: List[str] = []
        for block in paragraph_blocks:
            texts = re.findall(r"<w:t[^>]*>(.*?)</w:t>", block)
            if not texts:
                continue
            paragraph = unescape("".join(texts)).strip()
            if paragraph:
                paragraphs.append(paragraph)
        merged = "\n".join(paragraphs)
        return self._chunk_long_text(merged)

    def _parse_text_file(self, file_path: str) -> List[str]:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception as e:
            print(f"Warning: 解析文本失败({file_path}): {e}")
            return []
        return self._chunk_long_text(text)

    def _parse_document(self, file_path: str) -> List[str]:
        """根据文件后缀选择解析器。"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self._parse_pdf(file_path)
        if ext == ".docx":
            return self._parse_docx(file_path)
        if ext in {".txt", ".md"}:
            return self._parse_text_file(file_path)
        raise ValueError(f"不支持的RAG文档格式: {ext}")

    def build_index(self, sap_path: str, force_rebuild: bool = False):
        """
        为SAP.pdf文件构建向量索引。
        
        Args:
            sap_path: SAP.pdf文件的路径。
        """
        signature = self._get_source_signature(sap_path)

        if self.demo_mode:
            print("DEMO mode: building lexical RAG cache without embeddings.")
            parsed_docs = self._parse_document(sap_path)
            self.documents = self._dedupe_documents(parsed_docs)
            self.index = None
            if self.documents:
                pd.to_pickle(self.documents, self.docs_path)
            try:
                with open(self.meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "source_signature": signature,
                            "chunk_count": len(self.documents),
                            "index_path": self.index_path,
                            "built_at": int(time.time()),
                            "mode": "lexical_demo",
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            except Exception as e:
                print(f"Warning: failed to write index meta in demo mode: {e}")
            return

        # 默认复用索引，避免重复构建导致等待时间过长。
        if (
            not force_rebuild
            and os.path.exists(self.index_path)
            and os.path.exists(self.docs_path)
            and os.path.exists(self.meta_path)
        ):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("source_signature") == signature:
                    print("♻️  Reusing existing RAG index (same source signature).")
                    self.index = faiss.read_index(self.index_path)
                    self.documents = pd.read_pickle(self.docs_path)
                    return
            except Exception as e:
                print(f"Warning: failed to reuse cached index, rebuilding. reason={e}")

        print(f"Building vector index for source document: {sap_path}")
        parsed_docs = self._parse_document(sap_path)
        self.documents = self._dedupe_documents(parsed_docs)

        # 可选上限，用于快速实验。默认0表示不限制。
        try:
            # max_chunks = int(os.getenv("RAG_MAX_CHUNKS", "800"))
            max_chunks = int(os.getenv("RAG_MAX_CHUNKS", "0"))
        except Exception:
            max_chunks = 0
        if max_chunks > 0 and len(self.documents) > max_chunks:
            print(f"⚠️  RAG_MAX_CHUNKS={max_chunks}, truncating chunks from {len(self.documents)} to {max_chunks}")
            self.documents = self.documents[:max_chunks]
        
        if not self.documents:
            print("Warning: No text chunks extracted from PDF. RAG index will be empty.")
            return

        print(f"Generating embeddings for {len(self.documents)} document chunks via API...")
        embeddings = self._get_embeddings_in_batches(self.documents)
        
        if not embeddings:
            print("Error: Failed to generate any embeddings. RAG index cannot be built.")
            return

        if faiss is None:
            print("Warning: faiss 不可用，已回退为词法检索缓存。")
            pd.to_pickle(self.documents, self.docs_path)
            try:
                with open(self.meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "source_signature": signature,
                            "chunk_count": len(self.documents),
                            "index_path": self.index_path,
                            "built_at": int(time.time()),
                            "mode": "lexical_fallback",
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            except Exception as e:
                print(f"Warning: failed to write lexical fallback meta: {e}")
            return

        dimension = len(embeddings[0])
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings, dtype='float32'))
        
        # 将索引和文档内容持久化到硬盘
        faiss.write_index(self.index, self.index_path)
        pd.to_pickle(self.documents, self.docs_path)
        try:
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "source_signature": signature,
                        "chunk_count": len(self.documents),
                        "index_path": self.index_path,
                        "built_at": int(time.time()),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception as e:
            print(f"Warning: failed to write index meta: {e}")

        print("✅ SAP vector index built successfully.")

    @staticmethod
    def _lexical_search_documents(query: str, documents: List[str], k: int = 3) -> str:
        terms = {x for x in re.findall(r"[a-zA-Z0-9\u4e00-\u9fff]+", str(query or "").lower()) if x}
        if not terms or not documents:
            return "未检索到相关内容。"

        scored = []
        for doc in documents:
            text = str(doc or "")
            lowered = text.lower()
            score = sum(lowered.count(term) for term in terms)
            if score <= 0:
                continue
            scored.append((score, text))

        if not scored:
            return "未检索到相关内容。"
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = [text for _, text in scored[: max(1, int(k))]]
        return "\n---\n".join(hits)

    def search(self, query: str, k: int = 3) -> str:
        """
        对给定的查询执行相似度搜索。
        
        Args:
            query: 用户的查询字符串。
            k: 希望返回的最相关结果的数量。

        Returns:
            一个由换行符分隔的、包含Top-K个最相关文本块的字符串。
        """
        if self.demo_mode:
            if not self.documents and os.path.exists(self.docs_path):
                self.documents = pd.read_pickle(self.docs_path)
            return self._lexical_search_documents(query, self.documents, k=k)

        if self.index is None:
            # 尝试从磁盘加载索引
            if faiss is not None and os.path.exists(self.index_path) and os.path.exists(self.docs_path):
                self.index = faiss.read_index(self.index_path)
                self.documents = pd.read_pickle(self.docs_path)
            elif os.path.exists(self.docs_path):
                self.documents = pd.read_pickle(self.docs_path)
                return self._lexical_search_documents(query, self.documents, k=k)
            else:
                return "RAG索引未构建或加载。"

        query_embedding = self._get_embeddings_in_batches([query])
        
        if not query_embedding:
            return self._lexical_search_documents(query, self.documents, k=k)

        # 在FAISS索引中执行搜索
        distances, indices = self.index.search(np.array(query_embedding, dtype='float32'), k)
        
        # 将检索到的结果拼接成一个字符串
        hits = []
        for i in indices[0]:
            if 0 <= i < len(self.documents):
                hits.append(self.documents[i])
        return "\n---\n".join(hits) if hits else "未检索到相关内容。"
