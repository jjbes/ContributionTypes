# Install requirements
```
conda env create --file=environment.yml
conda activate ContributionTypes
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