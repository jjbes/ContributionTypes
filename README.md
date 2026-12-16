This repository contains the code and resources accompanying the paper:  
**Towards Reliable Paper Contributions Annotation in the ACL Rolling Review** 

Dataset and model are available on HuggingFace:   
https://huggingface.co/datasets/taln-ls2n/ARRContributions  
https://huggingface.co/taln-ls2n/ContriBERT-ACL

```
@inproceedings{aubert-beduchaud-etal-2026-towards,
    title = "Towards Reliable Paper Contributions Annotation in the {ACL} Rolling Review",
    author = "Aubert-B{\'e}duchaud, Julien  and
      Boudin, Florian  and
      Aizawa, Akiko  and
      Daille, Beatrice  and
      Dufour, Richard",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.178/",
    doi = "10.18653/v1/2026.findings-acl.178",
    pages = "3636--3653",
    ISBN = "979-8-89176-395-1",
    abstract = "With the rapid growth of scientific publications, researchers struggle to efficiently assess the relevance of numerous papers. Identifying the types of contributions an article makes can help readers quickly grasp its significance. The ACL Rolling Review (ARR) introduced a typology requiring authors to specify their contributions to improve review quality and fairness. However, the current typology lacks clear definitions and guidance, leading to inconsistent labeling and raising concerns about its reliability.Our re-annotation campaign reveals substantial disagreement between authors and domain experts. Moreover, the predictions of large language models (LLMs), when compared with expert annotations, tend to be close to those provided by the authors. These findings suggest a potential path toward better annotation reliability within the ARR process."
}
```

# Install requirements
```
uv sync
source .venv/bin/activate
```

# How to reproduce this dataset

```
cd data_processing
```

### Retrieving accepted ARR articles (Optional)
```
#Download papers from ARR containing contribution types
python 1.retrieve_arr_articles.py 

#Download ACL Anthology content 
curl https://aclanthology.org/anthology+abstracts.bib.gz --output anthology+abstracts.bib.gz
gzip -d anthology+abstracts.bib.gz
#Parse ACL Anthology content 
python 2.parse_acl_anthology.py

#Align papers from ARR to ACL Anthology
python 3.align_arr_with_anthology.py
```

### Retrieving PDFs content (Optional)
```
#Download PDFs from ACL Anthology that are aligned to ARR papers
python 4.download_acl_articles.py

#Extract content from PDFs (Requires nougat-ocr, may take up to several hours)
chmod u+x 5.extract_articles_content.sh
5.extract_articles_content.sh

#Parse content from matched papers
python 6.populate_articles_content.py
```

### Dataset generation

```
#Generate author annotated dataset
python 7.generate_dataset.py

#Populate dataset with human annotated contribution types
python 8.populate_annotations_data.py
```
