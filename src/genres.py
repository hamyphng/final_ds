"""Primary genre rule, priority-order fallback, genre families and fractional membership (Step 3, §6.1)."""
from __future__ import annotations

FAMILIES = {
    "Action / Adventure / Sci-Fi": ["Action", "Adventure", "Science Fiction", "Fantasy", "War", "Western"],
    "Comedy": ["Comedy"],
    "Drama / Romance": ["Drama", "Romance", "History", "Music", "Foreign"],
    "Thriller / Horror": ["Thriller", "Horror", "Mystery", "Crime"],
    "Family / Animation": ["Family", "Animation"],
    "Other": ["Documentary", "TV Movie"],
}
GENRE_TO_FAMILY = {g: fam for fam, gs in FAMILIES.items() for g in gs}
OTHER = "Other"  # also used for films with no genre (Revision 8)

# Fixed fallback order (§6.1): highest-ranked genre a film has wins.
PRIORITY_ORDER = [
    "Animation", "Documentary", "TV Movie", "Horror", "Science Fiction", "Fantasy", "War",
    "Western", "Family", "Music", "Action", "Adventure", "Thriller", "Crime", "Mystery",
    "History", "Romance", "Comedy", "Foreign", "Drama",
]
ALL_GENRES = sorted(PRIORITY_ORDER)

SPOTCHECK_N = 30
SPOTCHECK_MAX_DISAGREE = 9  # switch to PRIORITY_ORDER if more than 9 of 30 disagree and the fallback disagrees less (Revision 11)


def primary_first_listed(genre_names: list[str]) -> str | None:
    return genre_names[0] if genre_names else None


def primary_priority(genre_names: list[str]) -> str | None:
    ranked = [g for g in PRIORITY_ORDER if g in genre_names]
    return ranked[0] if ranked else None


def family_of(genre: str | None) -> str:
    return GENRE_TO_FAMILY.get(genre, OTHER) if genre else OTHER
