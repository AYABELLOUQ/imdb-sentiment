# Data

The dataset is not committed; download it from Kaggle:

**IMDB Dataset of 50K Movie Reviews**: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

```bash
# needs a Kaggle API token in ~/.kaggle/kaggle.json (Kaggle > Settings > Create New Token)
pip install kaggle
kaggle datasets download -d lakshmi25npathi/imdb-dataset-of-50k-movie-reviews -p data --unzip
```

The result must be `data/IMDB Dataset.csv` (50,000 rows; columns `review`, `sentiment`).

## Word2Vec vectors

`src/embeddings.py` gets the Google News Word2Vec vectors (300-d, 3M words) through
`gensim.downloader.load("word2vec-google-news-300")` on first run (~1.6 GB, cached in
`~/gensim-data`). If you already have the file, pass it with
`--w2v_path path/to/GoogleNews-vectors-negative300.bin.gz` (or the gensim-data `.gz`).
The embedding matrix built from it is cached in `cache/`, so the vectors are only read once.
