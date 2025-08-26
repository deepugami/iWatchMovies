from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class UserBasedCF:
	"""User-based collaborative filtering using cosine similarity."""

	def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
		self.ratings = ratings.copy()
		self.movies = movies.copy()
		# Build user-item matrix with users as rows and movies as columns
		self.user_item = self._build_user_item_matrix(self.ratings)
		# Pre-compute user-user cosine similarity
		self.user_sim = cosine_similarity(self.user_item)
		self.user_ids = self.user_item.index.to_list()
		self.movie_ids = self.user_item.columns.to_list()

	def _build_user_item_matrix(self, ratings: pd.DataFrame) -> pd.DataFrame:
		pivot = ratings.pivot_table(index="userId", columns="movieId", values="rating", aggfunc="mean")
		# Fill missing ratings with 0 (implicit missing)
		return pivot.fillna(0.0)

	def recommend_for_user(self, user_id: int, top_k: int = 10, min_sim: float = 0.0) -> pd.DataFrame:
		"""Recommend unseen movies for `user_id` ranked by predicted score.

		Prediction is a weighted sum of neighbor ratings by similarity, with small
		epsilon to avoid division by zero.
		"""
		if user_id not in self.user_item.index:
			raise ValueError(f"Unknown user_id: {user_id}")
		user_idx = self.user_ids.index(user_id)
		similarities = self.user_sim[user_idx]
		# Optionally zero-out very small similarities
		sim_masked = np.where(similarities >= min_sim, similarities, 0.0)

		# Ratings matrix (users x movies)
		R = self.user_item.values
		# Weighted sum of other users' ratings
		weighted_sum = sim_masked @ R
		sim_sums = np.abs(sim_masked).sum() + 1e-8
		pred = weighted_sum / sim_sums

		# Exclude items the user has already rated
		user_rated_mask = (R[user_idx] > 0)
		pred = np.where(user_rated_mask, -np.inf, pred)

		# Top-k indices
		top_indices = np.argsort(pred)[::-1][:top_k]
		movie_ids = [self.movie_ids[i] for i in top_indices]
		scores = [float(pred[i]) for i in top_indices]

		result = self.movies[self.movies["movieId"].isin(movie_ids)][["movieId", "title", "genres"]].copy()
		# Preserve ranking order
		order = pd.Categorical(result["movieId"], categories=movie_ids, ordered=True)
		result["_order"] = order
		result.sort_values("_order", inplace=True)
		result.drop(columns=["_order"], inplace=True)
		result["score"] = scores[: len(result)]
		return result.reset_index(drop=True)


