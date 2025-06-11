from collections import Counter
import json

from tqdm import tqdm

def align_acl_with_arr(acl_anthology, arr_dataset):
    acl_titles = {paper['title'].lower(): paper for paper in acl_anthology.values()}
    dataset = {}
    
    for paper in tqdm(arr_dataset):
        title_lower = paper['title'].lower()
        if title_lower in acl_titles:
            acl_entry = acl_titles[title_lower]
            dataset[acl_entry['id']] = {
                'acl_id': acl_entry['id'],
                'title': acl_entry['title'],
                'abstract': acl_entry['abstract'],
                'conference_name': acl_entry['conference']['name'],
                'conference_track': acl_entry['conference']['track'],
                'year': acl_entry['year'],
                'url': acl_entry['url'].rstrip('/') + '.pdf',
                'contribution_types': paper['contribution_types'],
                'openreview_id': paper['id'],
                'openreview_cycle':paper['cycle'],
                'openreview_history': paper['previous_versions'],
            }
    
    return dataset

def filter_conferences(dataset):
    conference_counter = Counter([paper['conference_name'] for paper in dataset.values()])
    conference_track_counter = Counter([paper['conference_track'] for paper in dataset.values()])
    
    filtered_dataset = {
        key:values for key,values in dataset.items() 
        if conference_counter[values['conference_name']] > 10 
        and conference_track_counter[values['conference_track']] > 10
    }

    return filtered_dataset

if __name__ == "__main__":
    acl_anthology = json.load(open("artifacts/acl_anthology.json"))
    arr_dataset = json.load(open("artifacts/papers_arr.json"))
    
    dataset = align_acl_with_arr(acl_anthology, arr_dataset)
    dataset = filter_conferences(dataset)

    with open('artifacts/papers_aligned.json', 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)
