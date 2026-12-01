"""Shopping briefs: what the customer asks for, in structured form.

In the MVP the structured fields are written by hand (configs/briefs_*.json).
In Phase 4 a language model will fill the same fields from free text.
"""
import json
from dataclasses import dataclass
from pathlib import Path

GENDERS = ("Men", "Women")
OCCASIONS = ("casual", "sports", "office", "smart_casual", "party")
BUDGET_TIERS = ("low", "medium", "high")

# An outfit template is the ordered list of slots an outfit must fill.
TEMPLATES = {
    "top_bottom_shoes": ("top", "bottom", "shoes"),
    "one_piece_shoes": ("one_piece", "shoes"),
}


@dataclass(frozen=True)
class Brief:
    """One shopping request after it has been turned into structure."""
    gender: str                          # "Men" or "Women"
    budget: float | None = None          # total budget for the whole outfit, in price units
    template: str = "top_bottom_shoes"   # key of TEMPLATES
    occasion: str | None = None          # one of OCCASIONS, or None if not stated
    exclude_colours: tuple = ()          # exact baseColour values
    exclude_article_types: tuple = ()    # exact articleType values
    text: str = ""                       # the request in the customer's words
    brief_id: str = ""
    budget_tier: str | None = None       # one of BUDGET_TIERS (for reporting only)

    def __post_init__(self):
        if self.gender not in GENDERS:
            raise ValueError(f"gender must be one of {GENDERS}, got {self.gender!r}")
        if self.template not in TEMPLATES:
            raise ValueError(f"template must be one of {tuple(TEMPLATES)}, got {self.template!r}")
        if self.template == "one_piece_shoes" and self.gender == "Men":
            raise ValueError("the catalogue has no men's one-piece items")
        if self.occasion is not None and self.occasion not in OCCASIONS:
            raise ValueError(f"occasion must be one of {OCCASIONS} or None, got {self.occasion!r}")
        if self.budget is not None and self.budget <= 0:
            raise ValueError("budget must be positive")
        if self.budget_tier is not None and self.budget_tier not in BUDGET_TIERS:
            raise ValueError(f"budget_tier must be one of {BUDGET_TIERS} or None")
        if isinstance(self.exclude_colours, str) or isinstance(self.exclude_article_types, str):
            raise ValueError("exclusions must be tuples of strings, not a single string")

    @property
    def slots(self):
        return TEMPLATES[self.template]


def brief_from_dict(d):
    """Build a Brief from one entry of a configs/briefs_*.json file."""
    return Brief(
        gender=d["gender"],
        budget=d.get("budget"),
        template=d.get("template", "top_bottom_shoes"),
        occasion=d.get("occasion"),
        exclude_colours=tuple(d.get("exclude_colours", ())),
        exclude_article_types=tuple(d.get("exclude_article_types", ())),
        text=d.get("text", ""),
        brief_id=d.get("id", ""),
        budget_tier=d.get("budget_tier"),
    )


def load_briefs(path):
    """Read a briefs file and return the list of Brief objects, in file order."""
    with open(Path(path), encoding="utf-8") as f:
        content = json.load(f)
    briefs = [brief_from_dict(d) for d in content["briefs"]]
    ids = [b.brief_id for b in briefs]
    if len(set(ids)) != len(ids):
        raise ValueError("brief ids must be unique")
    return briefs
