from dotenv import load_dotenv
from neo4j import GraphDatabase
import os
import json

load_dotenv()
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_CONNECTION_URI = os.getenv('NEO4J_CONNECTION_URI')
AUTH = (NEO4J_USERNAME, NEO4J_PASSWORD)

def save_to_graphdb(uri, auth, json_file):
    driver = GraphDatabase.driver(uri=uri, auth=auth)

    try:
        driver.verify_connectivity()
        print("Connection successful!")
    except Exception as e:
        print(f"Failed to connect to Neo4j: {e}")

    with open(json_file, "r", encoding="utf-8") as file:
        chapters = json.load(file)
    
    try:
        with driver.session() as session:
            for chapter in chapters:
                session.execute_write(create_chapter, chapter)
    finally:
        driver.close()

def create_chapter(tx, chapter):
    chapter_query = """
        MERGE (c:CHAPTER {name: $chapter_name, title: $chapter_title})
    """
    tx.run(chapter_query, chapter_name=chapter['chapter'], chapter_title=chapter['chapter_title'])

    for section in chapter['sections']:
        if section['section']:
            create_section(tx, section, chapter['chapter_title'])
        else:
            for article in section['articles']:
                create_article(tx, article, chapter['chapter_title'], belong_chapter=True)

def create_section(tx, section, chapter_title):
    section_query = """
        MERGE (s:SECTION {name: $section_name, title: $section_title})
        WITH s
        MATCH (c:CHAPTER {title: $chapter_title})
        MERGE (c)-[:HAS_SECTION]->(s)
    """
    
    tx.run(section_query, section_name=section['section'], section_title=section['section_title'], chapter_title=chapter_title)

    for article in section['articles']:
        create_article(tx, article, section['section_title'], belong_chapter=False)

def create_article(tx, article, parent_title, belong_chapter=True):
    """
    Args:
        parent_name: section or chapter name
        belong_section: Check if article belong to section or chapter
    """

    article_query = """
        MERGE (a:ARTICLE {name: $article_name, title: $article_title})
    """
    tx.run(article_query, article_name=article['article'], article_title=article['article_title'])

    if belong_chapter:
        relate_query = """
            MATCH (c:CHAPTER {title: $parent_title}), (a:ARTICLE {title: $article_title})
            MERGE (c)-[:HAS_ARTICLE]->(a)
        """
    else:
        relate_query = """
            MATCH (s:SECTION {title: $parent_title}), (a:ARTICLE {title: $article_title})
            MERGE (s)-[:HAS_ARTICLE]->(a)
        """
    tx.run(relate_query, parent_title=parent_title, article_title=article['article_title'])

    for clause in article['clauses']:
        create_clause(tx, clause, article['article_title'])

def create_clause(tx, clause, article_title):
    clause_query = """
        MERGE (cl:CLAUSE {name: $clause_name, content: $clause_content})
        WITH cl
        MATCH (a:ARTICLE {title: $article_title})
        MERGE (a)-[:HAS_CLAUSE]->(cl)
    """
    
    tx.run(clause_query, clause_name=clause['clause'], clause_content=clause['content'], article_title=article_title)

json_file = 'data.json'
save_to_graphdb(NEO4J_CONNECTION_URI, AUTH, json_file)
print('Data is save to neo4j !!!')