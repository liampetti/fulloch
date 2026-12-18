"""The sticker sheet in row-major order. IDs, not positions, are persisted."""

from dataclasses import dataclass

GROUPS = (
    "Fulloch milestones", "Practice habits", "Study skills", "Listening and discovery",
    "Conversation and growth", "Achievements", "Special rewards and travel", "Scenarios",
)
SCENARIOS = {
    "cafe": "Café", "bakery": "Bakery", "train": "Train station", "hotel": "Hotel",
    "shopping": "Shopping", "directions": "Directions", "restaurant": "Restaurant", "airport": "Airport",
}


@dataclass(frozen=True)
class Sticker:
    id: str
    name: str
    metric: str
    target: int
    requirement: str


SHEET = (
    # Each Fulloch milestone also requires the previous one.
    Sticker("fulloch-headset", "Study buddies", "tasks", 1, "Complete your first task"),
    Sticker("fulloch-reading", "Reader", "recalls", 5, "Recall 5 phrases in Beginner quizzes"),
    Sticker("fulloch-globe", "Explorer", "tasks", 25, "Complete 25 tasks"),
    Sticker("fulloch-glasses", "Scholar", "distinct", 10, "Recall 10 different phrases"),
    Sticker("fulloch-suitcase", "Traveller", "scenes", 2, "Complete 2 scenarios"),
    Sticker("fulloch-diploma", "Diplomat", "delayed", 5, "Recall 5 phrases due for spaced review"),
    Sticker("fulloch-cap", "Graduate", "scenes", 6, "Complete 6 scenarios"),
    Sticker("fulloch-trophy", "Champion", "advanced", 25, "Complete 25 Advanced tasks"),

    Sticker("flame", "On fire", "streak", 3, "Practise 3 days in a row"),
    Sticker("brain", "Long-term memory", "delayed", 10, "Recall 10 phrases due for spaced review"),
    Sticker("calendar", "Showing up", "days", 7, "Practise on 7 different days"),
    Sticker("hourglass", "Worth the wait", "delayed", 1, "Recall a phrase due for spaced review"),
    Sticker("clock", "Like clockwork", "streak", 7, "Practise 7 days in a row"),
    Sticker("puzzle", "Piece by piece", "recovered", 1, "Recall a previously missed phrase"),
    Sticker("mountain", "Summit", "days", 30, "Practise on 30 different days"),
    Sticker("chest", "Treasure hunter", "distinct", 15, "Recall 15 different phrases"),

    Sticker("picture-book", "First chapter", "repeats", 5, "Repeat 5 phrases correctly"),
    Sticker("book-stack", "Bookworm", "recalls", 50, "Answer 50 Beginner quiz questions correctly"),
    Sticker("notebook", "Field notes", "typed", 25, "Complete 25 tasks by typing"),
    Sticker("pencil", "Budding writer", "typed", 10, "Complete 10 tasks by typing"),
    Sticker("pen", "Wordsmith", "typed", 100, "Complete 100 tasks by typing"),
    Sticker("highlighter", "That stuck", "recalls", 1, "Answer a Beginner quiz question correctly"),
    Sticker("magnifier", "Look again", "recovered", 3, "Recall 3 different missed phrases"),
    Sticker("dictionary", "Word collector", "distinct", 5, "Recall 5 different phrases"),

    Sticker("headphones", "Finding your voice", "voice", 10, "Complete 10 tasks by voice"),
    Sticker("cassette", "On repeat", "repeats", 25, "Repeat 25 phrases correctly"),
    Sticker("globe-headset", "World service", "voice", 25, "Complete 25 tasks by voice"),
    Sticker("radio", "On air", "voice", 50, "Complete 50 tasks by voice"),
    Sticker("key", "Unlocked", "intermediate", 1, "Complete an Intermediate task"),
    Sticker("idea", "Aha moment", "repairs", 5, "Succeed after a retry on 5 tasks"),
    Sticker("compass", "Pathfinder", "scenes", 3, "Complete 3 scenarios"),
    Sticker("megaphone", "Speak up", "voice", 100, "Complete 100 tasks by voice"),

    Sticker("dialogue", "Let's talk", "roleplay", 5, "Complete 5 role-play turns"),
    Sticker("heart-bubble", "Making friends", "roleplay", 25, "Complete 25 role-play turns"),
    Sticker("music-bubble", "Sound check", "voice", 1, "Complete your first task by voice"),
    Sticker("star-bubble", "Shining start", "round_best", 5, "Recall all 5 phrases in one round"),
    Sticker("turtle", "Keep trying", "repairs", 1, "Succeed on a task after a retry"),
    Sticker("sprout", "Taking root", "tasks", 5, "Complete 5 tasks"),
    Sticker("plant", "Growing confidence", "tasks", 25, "Complete 25 tasks"),
    Sticker("flower", "In bloom", "tasks", 100, "Complete 100 tasks"),

    Sticker("cup", "Personal best", "tasks", 500, "Complete 500 tasks"),
    Sticker("cap", "Stepping up", "advanced", 1, "Complete an Advanced task"),
    Sticker("diploma", "Well versed", "intermediate", 25, "Complete 25 Intermediate tasks"),
    Sticker("crowned-globe", "Globetrotter", "roleplay", 100, "Complete 100 role-play turns"),
    Sticker("shield", "Resilience", "recovered", 5, "Recall 5 different missed phrases"),
    Sticker("rosette", "Rising star", "perfect", 3, "Recall all 5 phrases in 3 rounds"),
    Sticker("shooting-star", "Stargazer", "perfect", 10, "Recall all 5 phrases in 10 rounds"),
    Sticker("medal", "Going the distance", "tasks", 1000, "Complete 1,000 tasks"),

    Sticker("crowned-star", "Superstar", "advanced", 50, "Complete 50 Advanced tasks"),
    Sticker("diamond", "Brilliant", "delayed", 25, "Recall 25 phrases due for spaced review"),
    Sticker("crown", "Conversation royalty", "roleplay", 250, "Complete 250 role-play turns"),
    Sticker("watering-can", "Tending the garden", "days", 3, "Practise on 3 different days"),
    Sticker("heart", "Welcome back", "returns", 1, "Return after at least one day off"),
    Sticker("camera", "Sightseer", "scenes", 4, "Complete 4 scenarios"),
    Sticker("passport", "Frequent flyer", "scenes", 8, "Complete all 8 scenarios"),
    Sticker("tickets", "All aboard", "scenes", 2, "Complete 2 scenarios"),

    *(Sticker(key, name, key, 3, f"Complete 3 role-play turns: {name}") for key, name in SCENARIOS.items()),
)
CATALOGUE = {item.id: item for item in SHEET}
MILESTONES = SHEET[:8]
FIRST_RELEASE = {
    "fulloch-headset", "sprout", "plant", "flower", "star-bubble", "turtle",
    "dialogue", "pencil", "headphones", "calendar", "flame",
}


def unlocks(stats, earned):
    """Allow several milestones in one turn when skills were practised out of order."""
    available = set(earned)
    for index, item in enumerate(SHEET):
        if item.id in available or stats.get(item.metric, 0) < item.target:
            continue
        if 0 < index < len(MILESTONES) and SHEET[index - 1].id not in available:
            continue
        available.add(item.id)
        yield item.id


def collection(stats, earned, *, full=False, level=None, scenario=None, voice=True):
    """Choose a goal possible in the current lesson unless the learner pinned one."""
    items = []
    candidates = []
    attainable = {"tasks", "typed"}
    if voice:
        attainable.add("voice")
    if level == "beginner":
        attainable.update({"repeats", "recalls", "round_best", "distinct"})
    elif level:
        attainable.update({"roleplay", level, scenario})
    for index, item in enumerate(SHEET):
        row, col = divmod(index, 8)
        previous = SHEET[index - 1] if 0 < index < len(MILESTONES) else None
        blocked = previous and previous.id not in earned
        current = item.target if item.id in earned else min(stats.get(item.metric, 0), item.target)
        entry = {
            "id": item.id, "name": item.name, "asset": f"/static/stickers/{item.id}.webp",
            "current": current, "target": item.target, "earned": earned.get(item.id),
            "requirement": item.requirement + (" · Earn the previous milestone first" if blocked else ""),
        }
        if full:
            entry.update(group=GROUPS[row], row=row + 1, column=col + 1,
                         phase=2 if item.id in FIRST_RELEASE else 4, metric=item.metric)
        items.append(entry)
        if item.id in earned or blocked:
            continue
        if item.metric in attainable:
            candidates.append(entry)
    rank = next((item.name for item in reversed(MILESTONES) if item.id in earned), "Newcomer")
    result = {"count": len(earned), "total": len(items), "rank": rank, "pinned": stats.get("goal")}
    if full:
        return {**result, "items": items}
    recent = sorted((s for s in items if s["id"] in earned), key=lambda s: s["earned"], reverse=True)
    remaining = [s for s in items if s["id"] not in earned]
    goal = next((s for s in remaining if s["id"] == stats.get("goal")), None)
    if not goal:
        goal = min(candidates or remaining, key=lambda s: s["target"] - s["current"], default=None)
    suggested = None
    if level == "beginner" and "fulloch-glasses" in earned:
        suggested = "Intermediate"
    elif level == "intermediate" and "fulloch-cap" in earned:
        suggested = "Advanced"
    return {**result, "recent": recent[:5], "goal": goal, "suggested": suggested}
