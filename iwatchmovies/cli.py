from __future__ import annotations

import argparse
from typing import List

from .data_loader import load_datasets
from .content_based import ContentBasedRecommender
from .collaborative import UserBasedCF


def _cmd_content(args: argparse.Namespace) -> None:
	movies, _ = load_datasets(args.data_dir)
	model = ContentBasedRecommender(movies)
	if args.title:
		res = model.similar_by_title(args.title, top_k=args.top_k)
	else:
		genres: List[str] = [g.strip() for g in (args.genres or "").split(",") if g.strip()]
		res = model.similar_by_genres(genres, top_k=args.top_k)
	print(res.to_string(index=False))


def _cmd_collab(args: argparse.Namespace) -> None:
	movies, ratings = load_datasets(args.data_dir)
	model = UserBasedCF(ratings, movies)
	res = model.recommend_for_user(args.user_id, top_k=args.top_k)
	print(res.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="iWatchMovies - Simple Movie Recommendation System")
	parser.add_argument("--data-dir", default="data", help="Directory containing movies.csv and ratings.csv")
	sub = parser.add_subparsers(dest="command", required=True)

	# Content-based
	p_content = sub.add_parser("content", help="Content-based recommendations (by title or genres)")
	p_content.add_argument("--title", help="Movie title to find similar movies to")
	p_content.add_argument("--genres", help="Comma-separated genres, e.g. 'Action,Comedy'")
	p_content.add_argument("--top-k", type=int, default=10, help="Number of results to show")
	p_content.set_defaults(func=_cmd_content)

	# Collaborative
	p_collab = sub.add_parser("collab", help="User-based collaborative filtering recommendations")
	p_collab.add_argument("--user-id", type=int, required=True, help="Existing user ID")
	p_collab.add_argument("--top-k", type=int, default=10, help="Number of results to show")
	p_collab.set_defaults(func=_cmd_collab)

	return parser


def main() -> None:
	parser = build_parser()
	args = parser.parse_args()
	args.func(args)


if __name__ == "__main__":
	main()


