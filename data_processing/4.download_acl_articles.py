from concurrent.futures import ThreadPoolExecutor
import json
import os

import requests

if __name__ == "__main__":
    SAVE_DIR = "artifacts/pdfs"

    os.makedirs(SAVE_DIR, exist_ok=True)

    def download_pdf(url):
        path = os.path.join(SAVE_DIR, url.split("/")[-1])
        if not os.path.isfile(path):
            try:
                r = requests.get(url, stream=True)
                if r.status_code == 200:
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(8192):
                            f.write(chunk)
                    print(f"Downloaded: {path}")
            except Exception as e:
                print(f"Failed: {url} ({e})")

    papers_matched = json.load(open("artifacts/papers_aligned.json"))
    pdf_urls = [f"https://aclanthology.org/{data['acl_id']}.pdf" for data in papers_matched.values()]

    with ThreadPoolExecutor(max_workers=100) as executor:
        executor.map(download_pdf, pdf_urls)