from sentence_transformers import CrossEncoder
import numpy as np

class Reranker():
    def __init__(self, model_name: str = "itdainb/PhoRanker"):
        self.reranker = CrossEncoder(model_name, trust_remote_code=True)

    def __call__(self, query: str, passages: list[str]) -> tuple[list[float], list[str]]:
        # Combine query and passages into pairs
        query_passage_pairs = [[query, passage] for passage in passages]

        # Get scores from the reranker model
        scores = self.reranker.predict(query_passage_pairs)

        # Sort passages based on scores
        ranked_passages_index = [idx_passage for _, idx_passage in sorted(zip(scores, range(len(passages))), key=lambda x: x[0], reverse=True)]
      
        # Return just the passages index in ranked order
        return ranked_passages_index