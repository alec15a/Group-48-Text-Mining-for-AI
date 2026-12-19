# Group 48: Text Mining for AI

Final project on three text mining tasks, all tested on the same 300 sentences from the course:
sentiment analysis, named entity recognition (NER) and topic classification.

## Results

| Task | System | Macro F1 |
|---|---|---|
| Sentiment | VADER (word list and rules) | **0.604** |
| Sentiment | Naive Bayes, trained on SST + SUBJ | 0.575 |
| Sentiment | Naive Bayes, trained on airline tweets | 0.437 |
| NER | spaCy `en_core_web_sm` | **0.599** (whole entities) |
| Topic | DistilBERT, fine-tuned | **0.940** |
| Topic | Keyword list | 0.830 |
| Topic | TF-IDF + linear SVM | 0.756 |

## Notebooks

| File | What it does |
|---|---|
| `test-set.ipynb` | Size and label counts of the test set |
| `sentiment.ipynb` | VADER against Naive Bayes, with error analysis |
| `NER notebook.ipynb` | spaCy NER, with error analysis |
| `topic_analysis.ipynb` | Keyword list, SVM and DistilBERT, with error analysis |

## How to run

```
pip install pandas scikit-learn nltk spacy seqeval matplotlib scipy torch transformers==4.48.3 safetensors
python -m spacy download en_core_web_sm
python -m nltk.downloader vader_lexicon
```

Then open a notebook in Jupyter and choose Run > Run All Cells. You need an internet connection,
because the notebooks download their data. `torch` and `transformers` are only needed for the topic notebook.

## Data

The test files are only used for evaluation, never for training.

| Data | Used for | Source |
|---|---|---|
| `data/test/` | Evaluation | Provided by the course |
| `data/train/sst5_train.jsonl` | Sentiment: positive and negative | Stanford Sentiment Treebank (Socher et al. 2013), from [SetFit/sst5](https://huggingface.co/datasets/SetFit/sst5) |
| `data/train/subj_train.jsonl` | Sentiment: neutral | Subjectivity dataset (Pang & Lee 2004), from [SetFit/subj](https://huggingface.co/datasets/SetFit/subj) |
| `data/train/airline_tweets.csv` | Sentiment: comparison | Twitter US Airline Sentiment, from the course's Lab 3 |
| Downloaded by the notebook | Topic: movie and restaurant | [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) (Kotzias et al. 2015) |
| Downloaded by the notebook | Topic: book | [Multi-Domain Sentiment Dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/) (Blitzer et al. 2007) |
