from __future__ import annotations

import os
from typing import Tuple

import pandas as pd


def _resolve_csv_path(data_dir: str, filename: str) -> str:
	path = os.path.join(data_dir, filename)
	if not os.path.isfile(path):
		raise FileNotFoundError(f"Expected file not found: {path}")
	return path


def load_movies(data_dir: str = "data") -> pd.DataFrame:
	"""Load movies CSV with columns: movieId,title,genres.

	Returns a DataFrame with dtypes inferred and no missing `movieId`.
	"""
	movies_path = _resolve_csv_path(data_dir, "movies.csv")
	movies = pd.read_csv(movies_path)
	# Basic validation
	for col in ("movieId", "title", "genres"):
		if col not in movies.columns:
			raise ValueError(f"movies.csv missing required column: {col}")
	# Ensure types
	movies = movies.dropna(subset=["movieId", "title", "genres"]).copy()
	movies["movieId"] = movies["movieId"].astype(int)
	return movies


def load_ratings(data_dir: str = "data") -> pd.DataFrame:
	"""Load ratings CSV with columns: userId,movieId,rating.

	Returns a DataFrame with dtypes inferred and no missing IDs.
	"""
	ratings_path = _resolve_csv_path(data_dir, "ratings.csv")
	ratings = pd.read_csv(ratings_path)
	for col in ("userId", "movieId", "rating"):
		if col not in ratings.columns:
			raise ValueError(f"ratings.csv missing required column: {col}")
	ratings = ratings.dropna(subset=["userId", "movieId", "rating"]).copy()
	ratings["userId"] = ratings["userId"].astype(int)
	ratings["movieId"] = ratings["movieId"].astype(int)
	return ratings


def load_datasets(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Convenience loader returning (movies, ratings)."""
	return load_movies(data_dir), load_ratings(data_dir)


