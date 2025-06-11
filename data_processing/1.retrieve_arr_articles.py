import json

import requests
from tqdm import tqdm

if __name__ == "__main__":
    venues = [
        {"api": "v1", "year":2023, "month":"October"},
        {"api": "v1", "year":2023, "month":"December"},
        {"api": "v1", "year":2024, "month":"February"},
        {"api": "v2", "year":2024, "month":"April"},
        {"api": "v2", "year":2024, "month":"June"},
        {"api": "v2", "year":2024, "month":"August"},
        {"api": "v2", "year":2024, "month":"October"},
        {"api": "v2", "year":2024, "month":"December"},
        {"api": "v2", "year":2025, "month":"February"}
    ]
    base_urls = {
        "v1": "https://api.openreview.net/notes?invitation=aclweb.org/ACL/ARR/{year}/{month}/-/Blind_Submission&offset={offset}&limit=1000",
        "v2": "https://api2.openreview.net/notes?content.venueid=aclweb.org/ACL/ARR/{year}/{month}/Submission&offset={offset}&limit=1000"
    }

    arr_data = []

    for venue in tqdm(venues):
            notes = []
            offset = 0

            while True:
                url = base_urls[venue["api"]].format(year=venue["year"], month=venue["month"], offset=offset)
                response = requests.get(url).json()
                notes.extend(response['notes'])
                offset += 1000

                if len(notes) >= response["count"]:
                    break

            for note in notes:
                if 'contribution_types' in note['content'] and note['content']['contribution_types']:
                    title = note['content']['title']['value'] if type(note['content']['title']) == dict else note['content']['title']
                    contribution_types = note['content']['contribution_types']['value'] if type(note['content']['contribution_types']) == dict else note['content']['contribution_types']
                    
                    #Handle multiple versions of same article
                    existing_article = next((item for item in arr_data if item['title'] == title), None)
                    
                    if existing_article:
                        previous_versions = existing_article['previous_versions']
                        previous_versions.append(
                            {
                                'id': existing_article['id'],
                                'contribution_types': existing_article['contribution_types'],
                                'contribution_types_has_changed': existing_article['contribution_types'] != contribution_types,
                                'cycle': existing_article['cycle']
                            }
                        )
                            
                        existing_article.update({
                            'title':title,
                            'id': note['id'],
                            'contribution_types': contribution_types,
                            'cycle': f"{venue["month"]} {venue["year"]}",
                            'previous_versions': previous_versions,
                        })
                    else:
                        arr_data.append({
                            'title':title,
                            'id': note['id'],
                            'contribution_types':contribution_types,
                            'cycle': f"{venue["month"]} {venue["year"]}",
                            'previous_versions':[],
                        })

    with open('artifacts/papers_arr.json', 'w', encoding='utf-8') as f: 
        json.dump(arr_data, f, ensure_ascii=False, indent=4)