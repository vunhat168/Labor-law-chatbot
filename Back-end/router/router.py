from semantic_router import Route
from semantic_router.encoders import HuggingFaceEncoder
from semantic_router import SemanticRouter
from .sample import lawSample, smallTalkSample
from langdetect import detect
import re

class Router:
    def __init__(self, model_name="dangvantuan/vietnamese-embedding"):
        self.encoder = HuggingFaceEncoder(model_name=model_name)
        self.routes = self.initialize_routes()
        self.rl = SemanticRouter(encoder=self.encoder, routes=self.routes, auto_sync="local")

    def initialize_routes(self):
        labor_law = Route(
            name="1",
            score_thresold=0.5,
            utterances=lawSample
        )

        smalltalk = Route(
            name="2",
            score_thresold=0.3,
            utterances=smallTalkSample
        )

        return [labor_law, smalltalk]

    def route_query(self, query):
        """
        Classify the query type based on the content.
        """
        query = query.strip().lower() 

        if detect(query) != "vi":
            return 0

        patterns = {
            4: r"\b(?:khoản\s+\d+\b.*?\bđiều\s+\d+|điều\s+\d+\b.*?\bkhoản\s+\d+)\b",  # have specific clause and article
            5: r"\bkhoản\s+\d+\b(?!.*\bđiều\s+\d+\b)",  # only have specific clause
            6: r"(?:\bmục\s+\d+\b.*\bchương\s+([IVXLCDMivxlcdm]+|\d+)\b|\bchương\s+([IVXLCDMivxlcdm]+|\d+)\b.*\bmục\s+\d+\b)",  # have specific section and chapter
            7: r"\bmục\s+\d+\b(?!.*\bchương\s+([IVXLCDMivxlcdm]+|\d+)\b)",  # only have specific section, doesn't have chapter
            8: r"\bđiều\s+\d+\b",  # only have specific article
            9: r"\bchương\s+([IVXLCDMivxlcdm]+|\d+)\b"  # only have specific chapter
        }

        for query_type, pattern in patterns.items():
            if re.search(pattern, query, re.IGNORECASE):
                return query_type

        query_type = self.rl(query).name
        return int(query_type) if query_type else 3