import os
import pandas as pd
import fitz  # PyMuPDF
import faiss
import numpy as np
import time
from typing import List

# 从其他工具模块和配置文件中导入所需的内容
from .llm_handler import get_qwen_client
from config import FAISS_INDEX_PATH, EMBEDDING_MODEL_NAME

class RAGSystem:
    """
    负责处理非结构化文档（SAP.pdf）的检索增强生成（RAG）系统。
    它将PDF分块，使用外部API生成向量，并构建一个本地的FAISS索引以供快速检索。
    """
    def __init__(self):
        """
        初始化RAG系统，创建API客户端并设置参数。
        """
        print("Initializing RAG system...")
        self.client = get_qwen_client()
        self.embedding_model_name = EMBEDDING_MODEL_NAME
        # 根据通义千问embedding模型的API限制，设置批处理大小
        self.batch_size_limit = 10
        self.index = None
        self.documents = []
        print("✅ RAG system initialized.")

    def _get_embeddings_in_batches(self, texts: List[str]) -> List[List[float]]:
        """
        通过批处理方式，为一系列文本获取嵌入向量，以遵循API的并发限制。
        
        Args:
            texts: 需要进行向量化的文本块列表。

        Returns:
            一个包含所有文本块对应向量的列表。
        """
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size_limit):
            batch_texts = texts[i:i + self.batch_size_limit]
            # 实践中最好替换掉换行符以避免潜在问题
            batch_texts = [text.replace("\n", " ") for text in batch_texts]
            
            try:
                response = self.client.embeddings.create(input=batch_texts, model=self.embedding_model_name)
                batch_embeddings = [embedding.embedding for embedding in response.data]
                all_embeddings.extend(batch_embeddings)
                # 在两次API调用之间稍作停顿，是一种良好的实践，可以避免触发速率限制
                time.sleep(0.1)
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
                    docs.append(text)
        return docs

    def build_index(self, sap_path: str):
        """
        为SAP.pdf文件构建向量索引。
        
        Args:
            sap_path: SAP.pdf文件的路径。
        """
        print("Building vector index for SAP.pdf...")
        self.documents = self._parse_pdf(sap_path)
        
        if not self.documents:
            print("Warning: No text chunks extracted from PDF. RAG index will be empty.")
            return

        print(f"Generating embeddings for {len(self.documents)} document chunks via API...")
        embeddings = self._get_embeddings_in_batches(self.documents)
        
        if not embeddings:
            print("Error: Failed to generate any embeddings. RAG index cannot be built.")
            return

        dimension = len(embeddings[0])
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(embeddings, dtype='float32'))
        
        # 将索引和文档内容持久化到硬盘
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        pd.to_pickle(self.documents, FAISS_INDEX_PATH + ".pkl")

        print("✅ SAP vector index built successfully.")

    def search(self, query: str, k: int = 3) -> str:
        """
        对给定的查询执行相似度搜索。
        
        Args:
            query: 用户的查询字符串。
            k: 希望返回的最相关结果的数量。

        Returns:
            一个由换行符分隔的、包含Top-K个最相关文本块的字符串。
        """
        if self.index is None:
            # 尝试从磁盘加载索引
            if os.path.exists(FAISS_INDEX_PATH):
                self.index = faiss.read_index(FAISS_INDEX_PATH)
                self.documents = pd.read_pickle(FAISS_INDEX_PATH + ".pkl")
            else:
                return "RAG索引未构建或加载。"

        query_embedding = self._get_embeddings_in_batches([query])
        
        if not query_embedding:
            return "无法为查询生成向量。"

        # 在FAISS索引中执行搜索
        distances, indices = self.index.search(np.array(query_embedding, dtype='float32'), k)
        
        # 将检索到的结果拼接成一个字符串
        return "\n---\n".join([self.documents[i] for i in indices[0]])
