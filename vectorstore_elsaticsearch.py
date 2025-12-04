import os
from typing import List, Optional, Union, Dict, Any

from elasticsearch import Elasticsearch
from langchain_elasticsearch import ElasticsearchStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

# from src.logging.logging_config import logger


class ElasticsearchVectorStoreManager:
    """
    Production-grade Elasticsearch manager with in-memory BM25 caching.
    Full hybrid: BM25 (keyword) + similarity (semantic) + MMR (diversity).
    """

    def __init__(self, embeddings: Embeddings, es_url: str = "http://localhost:9200"):
        self.embeddings = embeddings
        self.es_url = es_url
        self._es = Elasticsearch(self.es_url)
        self._bm25_cache: Dict[str, Optional[BM25Retriever]] = {}  # index_name -> BM25 retriever

    def _build_final_name(self, collection_name: str, user_id: Optional[str] = None) -> str:
        return f"{user_id}_{collection_name}" if user_id else collection_name

    def _create_documents(
        self,
        documents: Union[List[str], List[Document]],
        metadata_list: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
    ) -> List[Document]:
        if isinstance(documents, list) and documents and isinstance(documents[0], Document):
            docs = [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in documents]
            if user_id:
                for doc in docs:
                    if "user_id" not in doc.metadata:
                        doc.metadata["user_id"] = user_id
            return docs

        docs: List[Document] = []
        for i, text in enumerate(documents):
            metadata = dict(metadata_list[i]) if metadata_list else {}
            if user_id:
                metadata["user_id"] = user_id
            docs.append(Document(page_content=text, metadata=metadata))
        return docs

    def create_collection(
        self,
        documents: Union[List[str], List[Document]],
        collection_name: str,
        metadata_list: Optional[List[dict]] = None,
        mode: str = "overwrite",
        user_id: Optional[str] = None,
    ) -> Optional[ElasticsearchStore]:
        if not documents:
            print("Documents list cannot be empty.")
            return None
        if mode not in ["overwrite", "append"]:
            print("Invalid mode. Must be 'overwrite' or 'append'.")
            return None

        index_name = self._build_final_name(collection_name, user_id)
        docs = self._create_documents(documents, metadata_list, user_id)

        try:
            if mode == "overwrite":
                if self._es.indices.exists(index=index_name):
                    self._es.indices.delete(index=index_name)
                    print(f"Deleted existing index '{index_name}' before overwrite.")

            # Create / append via from_documents
            vectorstore = ElasticsearchStore.from_documents(
                documents=docs,
                embedding=self.embeddings,
                index_name=index_name,
                es_url=self.es_url,
            )  # from_documents will create the index if needed[web:1][web:9]

            print(f"Created/updated index '{index_name}' in {mode} mode with {len(docs)} docs.")
            self._bm25_cache.pop(index_name, None)
            return vectorstore
        except Exception as e:
            print(f"Error creating index '{index_name}': {e}")
            return None

    def load_collection(self, collection_name: str, user_id: Optional[str] = None) -> Optional[ElasticsearchStore]:
        index_name = self._build_final_name(collection_name, user_id)
        try:
            if not self._es.indices.exists(index=index_name):
                print(f"Index '{index_name}' does not exist.")
                return None

            vectorstore = ElasticsearchStore(
                index_name=index_name,
                embedding=self.embeddings,
                es_url=self.es_url,
            )  # direct ctor uses existing index[web:1][web:9]

            print(f"Loaded index '{index_name}'.")
            return vectorstore
        except Exception as e:
            print(f"Error loading index '{index_name}': {e}")
            return None

    def add_documents(
        self,
        documents: Union[List[str], List[Document]],
        collection_name: str,
        metadata_list: Optional[List[dict]] = None,
        user_id: Optional[str] = None,
    ) -> Optional[List[str]]:
        if not documents:
            print("Documents list cannot be empty.")
            return None

        vectorstore = self.load_collection(collection_name, user_id)
        if not vectorstore:
            print(f"Failed to load index for '{collection_name}'.")
            return None

        docs = self._create_documents(documents, metadata_list, user_id)
        index_name = self._build_final_name(collection_name, user_id)

        try:
            ids = vectorstore.add_documents(docs)
            print(f"Added {len(docs)} docs to index '{index_name}'.")
            self._bm25_cache.pop(index_name, None)
            return ids
        except Exception as e:
            print(f"Error adding documents to '{index_name}': {e}")
            return None

    def delete_collection(self, collection_name: str, user_id: Optional[str] = None) -> bool:
        index_name = self._build_final_name(collection_name, user_id)
        try:
            if self._es.indices.exists(index=index_name):
                self._es.indices.delete(index=index_name)
                print(f"Deleted index '{index_name}'.")
                self._bm25_cache.pop(index_name, None)
                return True
            else:
                print(f"Index '{index_name}' not found for deletion.")
                return False
        except Exception as e:
            print(f"Error deleting index '{index_name}': {e}")
            return False

    # def get_collection_summary(self) -> Dict[str, Any]:
    #     try:
    #         # List all indices; you may want to restrict by a prefix
    #         result = self._es.indices.get(index="*")
    #         indices = sorted(result.keys())
    #         summary = {"total_collections": len(indices), "collections": indices}
    #         print(f"Elasticsearch has {len(indices)} indices.")
    #         return summary
    #     except Exception as e:
    #         print(f"Error fetching collection summary: {e}")
    #         return {}

    def list_user_collections(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        try:
            result = self._es.indices.get(index="*")
            all_indices = sorted(result.keys())

            if user_id:
                prefix = f"{user_id}_"
                indices = [idx for idx in all_indices if idx.startswith(prefix)]
            else:
                indices = all_indices

            summary = {
                "user_id": user_id,
                "total_collections": len(indices),
                "collections": indices,
            }
            print(f"User '{user_id}' has {len(indices)} indices.")
            return summary
        except Exception as e:
            print(f"Error listing indices for '{user_id}': {e}")
            return {}

    def load_docs_from_db(
        self, collection_name: str, user_id: Optional[str] = None
    ) -> List[Document]:
        """
        Load documents from Elasticsearch for BM25 cache.
        Assumes `content` is stored under `page_content` (LangChain default field).
        """
        index_name = self._build_final_name(collection_name, user_id)
        docs: List[Document] = []

        try:
            if not self._es.indices.exists(index=index_name):
                print(f"No index '{index_name}' found in ES.")
                return []

            # Simple scan to pull back all docs; adjust for prod (scroll/ search_after, size limits)
            query = {"query": {"match_all": {}}}
            resp = self._es.search(index=index_name, body=query, size=10_000)

            for hit in resp["hits"]["hits"]:
                source = hit.get("_source", {})
                text = source.get("page_content", "")  # field name used by ElasticsearchStore[web:1]
                metadata = source.get("metadata", {})
                docs.append(Document(page_content=text, metadata=metadata))

            print(f"Loaded {len(docs)} docs from index '{index_name}' for BM25.")
            return docs
        except Exception as e:
            print(f"Error fetching docs from index '{index_name}': {e}")
            return []

    def get_retriever(
        self,
        collection_name: str,
        user_id: Optional[str] = None,
        top_k: int = int(os.getenv("VECTOR_K", 2)),
    ) -> EnsembleRetriever:
        bm25_k = int(os.getenv("BM25_K", 2))
        ef = int(os.getenv("EF", 10))  # not directly used by ES, but kept to mirror your config
        bm25_weight = float(os.getenv("BM25_WEIGHT", 0.3))
        similarity_weight = float(os.getenv("SIMILARITY_WEIGHT", 0.3))
        mmr_weight = float(os.getenv("MMR_WEIGHT", 0.4))

        vectorstore = self.load_collection(collection_name, user_id)
        if not vectorstore:
            raise ValueError(f"Failed to load collection '{collection_name}'.")

        search_kwargs = {"k": top_k}
        retriever1 = vectorstore.as_retriever(
            search_type="similarity", search_kwargs=search_kwargs
        )  # dense similarity[web:1][web:9]
        retriever2 = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={**search_kwargs, "lambda_mult": 0.5},
        )  # dense MMR[web:1][web:9]

        # index_name = self._build_final_name(collection_name, user_id)
        # print(f"Cache before check: {self._bm25_cache}")

        # if index_name not in self._bm25_cache:
        #     docs = self.load_docs_from_db(collection_name, user_id)
        #     if docs:
        #         bm25 = BM25Retriever.from_documents(docs)
        #         bm25.k = bm25_k
        #         self._bm25_cache[index_name] = bm25
        #         print(f"Initialized fresh BM25 for '{index_name}' with {len(docs)} docs.")
        #     else:
        #         self._bm25_cache[index_name] = None
        #         print(f"No docs for BM25 in '{index_name}' (empty index).")
        # else:
        #     print(f"Using cached BM25 for '{index_name}'.")

        # bm25_retriever = self._bm25_cache.get(index_name)
        bm25_retriever = None

        if bm25_retriever:
            print("Using full hybrid (with BM25)")
            return EnsembleRetriever(
                retrievers=[bm25_retriever, retriever1, retriever2],
                weights=[bm25_weight, similarity_weight, mmr_weight],
            )
        else:
            print("\nFallback: Vector-only (no BM25)\n")
            norm_sim = similarity_weight / (similarity_weight + mmr_weight)
            norm_mmr = mmr_weight / (similarity_weight + mmr_weight)
            return EnsembleRetriever(
                retrievers=[retriever1, retriever2], weights=[norm_sim, norm_mmr]
            )

    def query(
        self,
        query: str,
        collection_name: str,
        top_k: int = 5,
        user_id: Optional[str] = None,
        **retriever_kwargs,
    ) -> Optional[List[Document]]:
        try:
            retriever = self.get_retriever(collection_name=collection_name, user_id=user_id, top_k=top_k, **retriever_kwargs)
            results = retriever.invoke(query)[:top_k]
            index_name = self._build_final_name(collection_name, user_id)
            print(
                f"ES-hybrid retrieved {len(results)} results for '{query[:50]}...' from '{index_name}'."
            )
            return results
        except Exception as e:
            print(f"Error in ES-hybrid query: {e}")
            return None



    


    def get_collection_details(self, collection_name: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        index_name = self._build_final_name(collection_name, user_id)
        
        try:
            if not self._es.indices.exists(index=index_name):
                print(f"Index '{index_name}' does not exist.")
                return {"error": f"Index '{index_name}' not found"}
            
            # Get index stats
            index_stats = self._es.indices.stats(index=index_name)
            total_docs = index_stats["indices"][index_name]["total"]["docs"]["count"]
            size_bytes = index_stats["indices"][index_name]["total"]["store"]["size_in_bytes"]
            size_mb = round(size_bytes / (1024 * 1024), 2)
            
            # Get index health and status via cluster health API
            health_info = self._es.cluster.health(index=index_name)
            health = health_info.get("status", "unknown")
            status = "open" if self._es.indices.exists(index=index_name) else "closed"
            
            details = {
                "index_name": index_name,
                "total_documents": total_docs,
                "size_mb": size_mb,
                "health": health,
                "status": status,
                "bm25_cached": index_name in self._bm25_cache and self._bm25_cache[index_name] is not None,
            }
            
            print(f"Collection '{index_name}' details: {total_docs} docs, {size_mb}MB, health: {health}, status: {status}")
            return details
            
        except Exception as e:
            print(f"Error getting details for '{index_name}': {e}")
            return {"error": str(e)}


    def get_collection_summary(self) -> Dict[str, Any]:
        """
        Enhanced summary with document counts for ALL collections.
        """
        try:
            # Get all indices
            result = self._es.indices.get(index="*")
            all_indices = sorted(result.keys())
            
            summary = {
                "total_collections": len(all_indices),
                "collections": [],
                "total_documents_all": 0
            }
            
            # Get stats for each index (batch stats call is more efficient)
            if all_indices:
                stats_result = self._es.indices.stats(index="*")
                
                for index_name in all_indices:
                    if index_name in stats_result["indices"]:
                        total_docs = stats_result["indices"][index_name]["total"]["docs"]["count"]
                        size_bytes = stats_result["indices"][index_name]["total"]["store"]["size_in_bytes"]
                        size_mb = round(size_bytes / (1024 * 1024), 2)
                        
                        summary["collections"].append({
                            "name": index_name,
                            "documents": total_docs,
                            "size_mb": size_mb
                        })
                        summary["total_documents_all"] += total_docs
                    else:
                        summary["collections"].append({
                            "name": index_name,
                            "documents": 0,
                            "size_mb": 0
                        })
            
            print(f"Elasticsearch summary: {len(all_indices)} indices, {summary['total_documents_all']} total docs")
            return summary
            
        except Exception as e:
            print(f"Error fetching collection summary: {e}")
            return {"error": str(e)}
