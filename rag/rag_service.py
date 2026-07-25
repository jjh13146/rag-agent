
"""
检索服务类：用户提问 → 向量检索 → 直接返回参考资料原文
"""
from langchain_core.documents import Document

from rag.vector_store import VectorStoreService


class RagRetrievalService:
    def __init__(self):
        self.vector_store = VectorStoreService()
        self.retriever = self.vector_store.get_retriever()

    def retrieve_docs(self, query: str) -> list[Document]:
        return self.retriever.invoke(query)

    def rag_retrieve(self, query: str) -> str:
        """检索并拼接参考资料原文，不做LLM总结，由Agent自行整合回答"""
        context_docs = self.retrieve_docs(query)

        if not context_docs:
            return "未检索到相关参考资料"

        context = ""
        for i, doc in enumerate(context_docs, 1):
            context += f"【参考资料{i}】{doc.page_content}\n"

        return context


if __name__ == '__main__':
    rag = RagRetrievalService()
    print(rag.rag_retrieve("小户型适合哪些扫地机器人"))
