from docx import Document
import re
import json

def read_docfile(file_path):
    doc = Document(file_path)
    texts = []

    for para in doc.paragraphs:
        text = para.text
        if text:
            texts.append(text)
    
    return "\n".join(texts)

def extract_references(text):
    pattern = r"(khoản \d+(?:, khoản \d+)* Điều \d+|Điều \d+)"
    matches = re.findall(pattern, text)
    refer = []
    for match in matches:
        if match.startswith("khoản"):
            parts = match.split(" Điều ")
            khoan_part = parts[0]
            dieu_part = "Điều " + parts[1]
            khoan_list = khoan_part.replace("khoản", "").strip().split(", ")
            for khoan in khoan_list:
                refer.append(f"khoản {khoan.strip()} {dieu_part}")
        else:
            refer.append(match)
    return refer

def parse_data_to_json(texts):
    chapters = []
    current_chapter = None
    current_section = None
    current_article = None
    i = 0

    while i < len(texts):
        text = texts[i].strip()

        # Chapter process
        if text.startswith("Chương"):
            if current_chapter:
                if current_section:
                    if current_article:
                        current_section["articles"].append(current_article)
                        current_article = None
                    current_chapter["sections"].append(current_section)
                    current_section = None
                chapters.append(current_chapter)

            current_chapter = {
                "chapter": text,
                "chapter_title": texts[i+1].strip(),
                "sections": []
            }
            i += 2

        # Section process
        elif text.startswith("Mục"):
            if current_section:
                if current_article:
                    current_section["articles"].append(current_article)
                    current_article = None
                current_chapter["sections"].append(current_section)
            
            current_section = {
                "section": text,
                "section_title": texts[i+1].strip(),
                "articles": []
            }
            i += 2
        
        # Article processprocess
        elif text.startswith("Điều"):
            if current_section == None:
                current_section = {
                    "section": "",
                    "articles": []
                }

            elif current_article:
                current_section["articles"].append(current_article)

            current_article = {
                "article": text.split(".")[0].strip(),
                "article_title": text.split(".")[1].strip(),
                "clauses": []
            }
            i += 1

            # Check if theres are short sentences before clauses
            if i < len(texts) and texts[i].strip() and re.match(r"^\D", texts[i].strip()):
                sentence = texts[i].strip()
                i += 1
            else:
                sentence = ""
                

            flag = False # Check if article have clauses
            while i < len(texts) and texts[i].strip() and texts[i].strip()[0].isdigit():
                flag = True
                clause = f"Khoản {texts[i].strip()[0]}"
                clause_content = texts[i].strip()[2:].strip()
                i += 1

                # Sentence in clause process
                while i < len(texts) and texts[i].strip() and \
                    not re.match(r"^(Chương\s+[IVXLCDM]+|Mục\s+\d+|Điều\s+\d+)", texts[i].strip()) and not texts[i].strip()[0].isdigit():
                    clause_content += " " + texts[i].strip()
                    i += 1
                
                references = extract_references(clause_content)
                current_article["clauses"].append({
                    "clause": clause,
                    "content": clause_content,
                    "references": references
                })
            
            if sentence:
                if flag:
                    current_article["leading"] = sentence
                else:
                    references = extract_references(sentence)
                    current_article["clauses"].append({
                        "clause": "",
                        "content": sentence,
                        "references": references
                    })
        else:
            i += 1

    if current_article:
        current_section["articles"].append(current_article)
    if current_section:
        current_chapter["sections"].append(current_section)
    if current_chapter:
        chapters.append(current_chapter)

    return chapters

file_path = "Bộ luật-45-2019-QH14.docx"
data = read_docfile(file_path)
texts = data.split("\n")
json_data = parse_data_to_json(texts)

with open("data.json", "w", encoding="utf-8") as file:
    json.dump(json_data, file, ensure_ascii=False, indent=4)
    print("Data has been save to data.json")