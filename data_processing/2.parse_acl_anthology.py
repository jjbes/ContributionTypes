import json

from pybtex.database import parse_file
from pylatexenc.latex2text import LatexNodes2Text
from tqdm import tqdm

def url_to_key(url):
    return list(filter(None, url.split("/")))[-1]

def parse_acl_anthology(bib_data):
    acl_anthology = {}
    
    for _, entry in tqdm(bib_data.entries.items()):
        year = int(entry.fields['year'])
        if year not in {2023, 2024, 2025}:
            continue
        
        acl_id = url_to_key(entry.fields['url'])
        acl_key = acl_id.split(".")[1]
        conf_name, conf_track = acl_key.split("-")[0], acl_key.split("-")[1]
        conf_track = None if conf_track == '1' else conf_track  # Remove unnamed tracks
        
        conference = {'name': conf_name, 'track': conf_track}
        if "findings" in acl_key:
            conference = {'name': conf_track, 'track': conf_name}  # Findings are inverted
        
        acl_anthology[acl_id] = {
            'id': acl_id,
            'url': entry.fields['url'],
            'conference': conference,
            'title': LatexNodes2Text().latex_to_text(entry.fields['title']),
            'abstract': LatexNodes2Text(math_mode='verbatim').latex_to_text(entry.fields.get('abstract', '')),
            'year': year
        }
    
    return acl_anthology

if __name__ == "__main__":
    bib_data = parse_file('anthology+abstracts.bib')
    
    acl_anthology = parse_acl_anthology(bib_data)
    
    with open('artifacts/acl_anthology.json', 'w', encoding='utf-8') as f:
        json.dump(acl_anthology, f, ensure_ascii=False, indent=4)
