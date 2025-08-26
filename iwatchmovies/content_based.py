from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
	"""Content-based recommender using TF-IDF on genres and cosine similarity."""

	def __init__(self, movies: pd.DataFrame) -> None:
		self.movies = movies.reset_index(drop=True).copy()
		self._tfidf: Optional[TfidfVectorizer] = None
		self._tfidf_matrix: Optional[np.ndarray] = None
		self._build_index()

	def _normalize_genres(self, raw: str) -> str:
		if pd.isna(raw) or raw == "(no genres listed)":
			return ""
		# Replace '|' with space to treat each as a token
		return raw.replace("|", " ").lower()

	def _build_index(self) -> None:
		texts = self.movies["genres"].fillna("").map(self._normalize_genres).tolist()
		self._tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w[\w\-]+\b")
		self._tfidf_matrix = self._tfidf.fit_transform(texts)

	def _top_k(self, sim_row: np.ndarray, top_k: int, exclude_idx: Optional[int] = None) -> List[int]:
		# argsort descending, ignore the item itself when querying by title
		idx = np.argsort(sim_row)[::-1]
		if exclude_idx is not None:
			idx = [i for i in idx if i != exclude_idx]
		return idx[:top_k]

	def similar_by_title(self, title: str, top_k: int = 10) -> pd.DataFrame:
		"""Return top-k similar movies given a title."""
		matches = self.movies[self.movies["title"].str.lower() == title.lower()]
		if matches.empty:
			raise ValueError(f"Title not found: {title}")
		row_index = int(matches.index[0])
		score_row = cosine_similarity(self._tfidf_matrix[row_index], self._tfidf_matrix).ravel()
		top_idx = self._top_k(score_row, top_k=top_k, exclude_idx=row_index)
		return self._format_results(top_idx, score_row)

	def similar_by_genres(self, genres: List[str], top_k: int = 10) -> pd.DataFrame:
		"""Return top-k movies similar to a synthetic genre query."""
		query = " ".join(g.lower().strip() for g in genres if g.strip())
		if not query:
			raise ValueError("At least one genre is required")
		query_vec = self._tfidf.transform([query])
		scores = cosine_similarity(query_vec, self._tfidf_matrix).ravel()
		top_idx = self._top_k(scores, top_k=top_k)
		return self._format_results(top_idx, scores)

	def _format_results(self, indices: List[int], scores: np.ndarray) -> pd.DataFrame:
		result = self.movies.loc[indices, ["movieId", "title", "genres"]].copy()
		result["score"] = [float(scores[i]) for i in indices]
		return result.reset_index(drop=True)


