import json
from pathlib import Path

from bs4 import BeautifulSoup
import marko
from tqdm import tqdm

def get_abstract(content):
    soup = BeautifulSoup(content, "html.parser")
    abstract_section = next((section for section in soup.find_all('h6') if "abstract" in section.get_text().lower()), None)
    
    if abstract_section:
        # Get content between abstract and the next section
        abstract = ''
        for sibling in abstract_section.find_next_siblings():
            if sibling.name == 'h2':
                break
            
            abstract = abstract + '\n' + sibling.get_text()

        return abstract
    return None

def get_content(content):
    soup = BeautifulSoup(content, "html.parser")
    sections_title = [section for section in soup.find_all('h2')]
    sections_content = []
    for section_title in sections_title:    
        # Get content between current section and the next
        section_content = []
        for sibling in section_title.find_next_siblings():
            if sibling.name == 'h2':
                break

            paragraphs = sibling.get_text().split("\n")
            for paragraph in paragraphs:
                if(paragraph):
                    section_content.append(paragraph.strip())
        
        sections_content.append({section_title.get_text(): section_content})
    return sections_content

def open_file(path):
    with open(path, "r", encoding="utf-8") as file:
        content = marko.convert(file.read())
    return content

if __name__ == '__main__':
    with open("artifacts/papers_aligned.json", "r", encoding="utf-8") as f:
        papers_aligned = json.load(f)

    mmd_files = [path.stem.replace('.mmd', '') for path in sorted(Path('artifacts/mmds').rglob('*.mmd'))]
    acl_matched_keys = list(papers_aligned.keys())

    for key in tqdm(acl_matched_keys):
        if key not in mmd_files:
            del papers_aligned[key]
            continue

        mmd_file = open_file(f'artifacts/mmds/{key}.mmd')

        if not papers_aligned[key]["abstract"]:
            papers_aligned[key]["abstract"] = get_abstract(mmd_file)

        papers_aligned[key]["article_content"] = json.dumps(get_content(mmd_file))

    with open("artifacts/papers_aligned+content.json", 'w') as file:
        json.dump(papers_aligned, file, indent=2)
