## Movie Recommendation System (AI/ML)

This project provides two simple recommenders:
- Content-based filtering using TF-IDF on genres + cosine similarity
- User-based collaborative filtering using cosine similarity on the user–item matrix

### Setup

1) Create a virtual environment (recommended) and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

2) Project layout:

```
.
├── data/
│   ├── movies.csv
│   └── ratings.csv
├── iwatchmovies/
│   ├── __init__.py
│   ├── cli.py
│   ├── collaborative.py
│   ├── content_based.py
│   └── data_loader.py
├── README.md
└── requirements.txt
```

### Usage

You can run the CLI using Python's module execution from the project root:

```bash
python -m iwatchmovies.cli --help
```

#### Content-based recommendations

- By movie title (find similar movies):

```bash
python -m iwatchmovies.cli content --title "The Matrix" --top-k 10
```

- By genre list (comma-separated):

```bash
python -m iwatchmovies.cli content --genres "Action,Sci-Fi" --top-k 10
```

#### Collaborative filtering (user-based)

Recommend new movies for an existing user based on similar users' ratings:

```bash
python -m iwatchmovies.cli collab --user-id 1 --top-k 10
```

### Notes

- The sample `data/` is small and for demonstration only. Replace with your own CSVs (same schema) to improve results.
- If you add more metadata (e.g., descriptions), you can extend the content-based model to use that text as well.

