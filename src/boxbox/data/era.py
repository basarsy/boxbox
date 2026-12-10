def era_for_season(season: int) -> str:
    if season == 2026:
        return "2026"
    if 2022 <= season <= 2025:
        return "2022_2025"
    raise ValueError(f"no regulation era defined for season {season}")
