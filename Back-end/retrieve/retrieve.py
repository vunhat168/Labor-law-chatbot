from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.fastembed_sparse import FastEmbedSparse
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import models
from neo4j import GraphDatabase
import re
import roman
import os
from dotenv import load_dotenv
from .reranker import Reranker

load_dotenv()
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_CONNECTION_URI = os.getenv('NEO4J_CONNECTION_URI')
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)

QDRANT_COLLECTION_NAME = os.getenv('QDRANT_COLLECTION_NAME')
QDRANT_URL= os.getenv('QDRANT_URL')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY')

class Retriever:
    def __init__(self):
        embedding_model = HuggingFaceEmbeddings(model_name="bkai-foundation-models/vietnamese-bi-encoder")
        sparse_embedding = FastEmbedSparse(model_name="Qdrant/BM25")

        self.vector_store = QdrantVectorStore.from_existing_collection(
            embedding=embedding_model,
            collection_name=QDRANT_COLLECTION_NAME,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            sparse_embedding=sparse_embedding,
            retrieval_mode=RetrievalMode.HYBRID,
        )

        self.retriever = self.vector_store.as_retriever()
        self.reranker = Reranker()
        self.driver = GraphDatabase.driver(NEO4J_CONNECTION_URI, auth=AUTH)

        self.methods = {
            0: self.unknown,                # Different language
            1: self.labor_law,              # General
            2: self.smalltalk,              # Smalltalk
            3: self.unrelated,              # Unrelated to labor law
            4: self.clause_with_article,        
            5: self.clause_no_article,        
            6: self.section_with_chapter,     
            7: self.section_no_chapter,       
            8: self.article_only,        
            9: self.chapter_only,         
        }

    def unknown(self, query):
        return query

    def labor_law(self, query, top_k=10, top_n=5, rerank=False):

        results = self.retriever.get_relevant_documents(query, k=top_k)

        passages = [doc.page_content for doc in results]
        idx_passages = self.reranker(query, passages)
        results = [results[i] for i in idx_passages]

        res = {}
        refers = set()
        for doc in results[:top_n]:
            article = doc.metadata['article']
            if article == "Điều 3":
                if article not in res:
                    res[article] = {'title': doc.metadata['article_title'],
                                    'content': set([doc.page_content])}
                else: res[article]['content'].add(doc.page_content)
                if doc.metadata['references']: refers.update(doc.metadata['references'])
            
            elif article not in res:
                res[article] = {'title': doc.metadata['article_title']}

                filter_condition = models.Filter(must=[models.FieldCondition(
                                                        key="metadata.article", 
                                                        match=models.MatchValue(value=article),
                                                    )])
                temp = self.retriever.get_relevant_documents(query="", k=100, filter=filter_condition)
                res[article]['content'] = set([d.page_content for d in temp])
                for art in temp:
                    if art.metadata['references']: refers.update(art.metadata['references'])

        for ref in refers:
            match_ = re.match(r"(?:Khoản\s*(\d+)\s*)?điều\s*(\d+)", ref, re.IGNORECASE)
            refer_clause = match_.group(1)
            refer_article = f"Điều {match_.group(2)}"
            if refer_article not in res:
                res[refer_article] = {'title': None, 'content': set()}
            filter_condition2 = models.Filter(must=[models.FieldCondition(
                                                        key="metadata.article",
                                                        match=models.MatchValue(
                                                        value=refer_article))] )
            if refer_clause:
              filter_condition2.must.append(models.FieldCondition(
                                                key="metadata.clause",
                                                match=models.MatchValue(value=f"Khoản {refer_clause}")))
            temp2 = self.retriever.get_relevant_documents(query="", k=100, filter=filter_condition2)
            res[refer_article]['content'].update([d.page_content for d in temp2])
            res[refer_article]['title'] = temp2[0].metadata['article_title']

        context_lines = []
        for key, value in res.items():
            context_lines.append(f"{key}: {value['title']}")
            context_lines.extend(value['content'])
            context_lines.append("")

        return "\n".join(context_lines)

    def smalltalk(self, query):
        return query

    def unrelated(self, query):
        return "Xin lỗi, câu hỏi này không phải lĩnh vực của tôi."

    def section_no_chapter(self, query):
        return "Vui lòng chọn Chương cụ thể."

    def section_with_chapter(self, query):
        # Get section and chapter from query
        match = re.search(r"(mục\s+(\d+).*\bchương\s+(\w+)|chương\s+(\w+).*\bmục\s+(\d+))", query, re.IGNORECASE)
        section = int(match.group(2)) if match.group(2) else int(match.group(5))
        chapter = match.group(3).upper() if match.group(3) else match.group(4).upper()

        # Chapter processprocess
        if chapter.isdigit():
            chapter_number = int(chapter)
            chapter_roman = roman.toRoman(chapter_number)
        else:
            try:
                chapter_number = roman.fromRoman(chapter)
                chapter_roman = chapter
            except roman.InvalidRomanNumeralError:
                return f"'{chapter}' không phải là số hoặc số La Mã hợp lệ."

        if chapter_number < 1 or chapter_number > 177:
            return f"Luật lao động Việt Nam không có Chương {chapter}."

        # Retrieve fron graphdb
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (ch:CHAPTER)-[:HAS_SECTION]->(sec:SECTION)-[:HAS_ARTICLE]->(art:ARTICLE)
                WHERE ch.name =~ $chapter_pattern AND sec.name =~ $section_pattern
                RETURN ch.name AS chapter, sec.name AS section, art.name AS article,
                       ch.title AS chapter_title, sec.title AS section_title, art.title AS article_title
                """,
                chapter_pattern=f"Chương {chapter_roman}",
                section_pattern=f"Mục {section}"
            )

            records = result.data()
            if not records:
                return f"Chương {chapter_roman} không có mục {section}."

            context = [f"{records[0]['chapter']} {records[0]['chapter_title']}  - {records[0]['section']} {records[0]['section_title']}:"]
            for record in records:
                context.append(f"    - {record['article']} {record['article_title']}")

            return "\n".join(context)

    def clause_no_article(self, query):
        return "Vui lòng chọn Điều cụ thể."

    def clause_with_article(self, query):
        match = re.search(r"(khoản\s+(\d+).*\bđiều\s+(\d+)|điều\s+(\d+).*\bkhoản\s+(\d+))", query, re.IGNORECASE)
        clause = match.group(2) if match.group(2) else match.group(5)
        article = match.group(3) if match.group(3) else match.group(4)
        
        if int(article) < 1 or int(article) > 220:
            return f'Luật lao động Việt Nam không có Điều {article}'

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a:ARTICLE)-[:HAS_CLAUSE]->(c:CLAUSE)
                WHERE a.name = $article_name AND c.name = $clause_name
                RETURN a.name AS article, a.title AS article_title,
                       c.name AS clause, c.content AS clause_content
                """,
                article_name = f"Điều {article}",
                clause_name = f"Khoản {clause}",
            )
            record = result.single()
            if record:
                context = f"{record['article']} {record['article_title']}:\n{record['clause']} {record['clause_content']}"
                return context
            return f"Điều {article} không có Khoản {clause}."


    def article_only(self, query):
        match = re.search(r"điều\s+(\d+)", query, re.IGNORECASE)
        article = match.group(1)

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a:ARTICLE)-[:HAS_CLAUSE]->(c:CLAUSE)
                WHERE a.name = $article_name
                RETURN a.name AS article, 
                       c.name AS clause, c.content AS clause_content
                """,
                article_name=f"Điều {article}",
            )

            records = result.data()
            if not records:
                return f'Luật lao động Việt Nam không có Điều {article}'

            context = [f"{records[0]['article']}:"]
            for record in records:
                context.append(f"{record['clause']} {record['clause_content']}")
            return "\n".join(context)


    def chapter_only(self, query):
        match = re.search(r"chương\s+(\w+)", query, re.IGNORECASE)
        chapter = match.group(1).upper()

        if chapter.isdigit():
            chapter_number = int(chapter)
            chapter_roman = roman.toRoman(chapter_number)
        else:
            try:
                chapter_number = roman.fromRoman(chapter)
                chapter_roman = chapter
            except roman.InvalidRomanNumeralError:
                return f"'{chapter}' không phải là số hoặc số La Mã hợp lệ."

        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (ch:CHAPTER)
                WHERE ch.name = $chapter_name
                OPTIONAL MATCH (ch)-[:HAS_SECTION]->(sec:SECTION)-[:HAS_ARTICLE]->(art:ARTICLE)
                OPTIONAL MATCH (ch)-[:HAS_ARTICLE]->(art_direct:ARTICLE)
                RETURN ch.name AS chapter, ch.title AS chapter_title,
                       sec.name AS section, sec.title AS section_title,
                       art.name AS article, art.title AS article_title,
                       art_direct.name AS direct_article, art_direct.title AS direct_article_title
                """,
                chapter_name=f"Chương {chapter_roman}"
            )

            records = result.data()
            if not records:
                return f"Không tìm thấy dữ liệu cho Chương {chapter}."

            context = [f"{records[0]['chapter']} {records[0]['chapter_title']}:"]
            sections = {}
            direct_articles = []

            for record in records:
                if record['section']:
                    section_name = f"{record['section']} {record['section_title']}"
                    article_name = f"{record['article']} {record['article_title']}"
                    if section_name not in sections:
                        sections[section_name] = []
                    if article_name:
                        sections[section_name].append(article_name)
                if record['direct_article']:
                    direct_articles.append(f"{record['direct_article']} {record['direct_article_title']}")

            for section, articles in sections.items():
                context.append(f"{section}:")
                for article in articles:
                    context.append(f"   - {article}")

            if direct_articles:
                for article in direct_articles:
                    context.append(f"   - {article}")

            return "\n".join(context)

    def retrieve(self, queries, types):
        context = ""
        for q, t in zip(queries, types):
            context += self.methods[t](q) + "\n----------------"

        return context