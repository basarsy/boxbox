import type { Compound, SectorKind } from "../api";

export const SECTOR_COLORS: Record<SectorKind, string> = {
  slow: "#d9534f",
  medium: "#f0ad4e",
  fast: "#5cb85c",
  straight: "#5bc0de",
  traction: "#a37fd1",
};

export const COMPOUND_COLORS: Record<Compound, string> = {
  SOFT: "#e8002d",
  MEDIUM: "#ffd12e",
  HARD: "#f0f0f0",
  INTERMEDIATE: "#39b54a",
  WET: "#1e6fdc",
  UNKNOWN: "#888888",
};

export function compoundColor(c: string | null | undefined): string {
  return COMPOUND_COLORS[(c ?? "UNKNOWN") as Compound] ?? COMPOUND_COLORS.UNKNOWN;
}
