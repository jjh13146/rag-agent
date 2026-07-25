"""Initialize the FAISS knowledge base from data/ documents."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from rag.vector_store import VectorStoreService

print("Initializing knowledge base...")
vs = VectorStoreService()
vs.load_document()

# Verify
retriever = vs.get_retriever()
result = retriever.invoke("扫地机器人")
print(f"\nVerification - search '扫地机器人': {len(result)} results")
if result:
    print(f"  First result: {result[0].page_content[:100]}...")

print("\nKnowledge base initialization complete!")
