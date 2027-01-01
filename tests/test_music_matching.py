import numpy as np
import pytest

from tools import music_matching as matching


def test_normalize_title_strips_remaster_live_and_feat_suffixes():
    assert matching._normalize_title("Yesterday (2009 Remaster)") == "yesterday"
    assert matching._normalize_title("Yesterday - Remastered 2015") == "yesterday"
    assert matching._normalize_title("Africa (Live)") == "africa"
    assert matching._normalize_title("Blinding Lights feat. Someone") == "blinding lights"
    assert matching._normalize_title(None) == ""


def test_title_similarity_exact_and_substring():
    assert matching._title_similarity("Yesterday", "Yesterday (2009 Remaster)") == 1.0
    assert matching._title_similarity("yesterday", "Yesterday") == 1.0
    assert matching._title_similarity("Yesterday", "Get Back") < 0.5
    assert matching._title_similarity("", "Yesterday") == 0.0


def test_artist_similarity_matches_featured_artist():
    artists = [{"name": "Main Artist"}, {"name": "Featured Star"}]
    assert matching._artist_similarity("Featured Star", artists) == 1.0
    assert matching._artist_similarity("Nobody Relevant", artists) < 0.5
    assert matching._artist_similarity("Featured Star", []) == 0.0


def test_best_track_excludes_low_confidence_candidates():
    tracks = [
        {
            "name": "Completely Unrelated",
            "artists": [{"name": "Someone Else"}],
            "uri": "x",
            "popularity": 90,
        },
    ]
    assert matching._best_track(tracks, "The Beatles", "Yesterday") is None


def test_best_track_breaks_near_ties_by_popularity():
    tracks = [
        {
            "name": "Yesterday - Remastered 2015",
            "artists": [{"name": "The Beatles"}],
            "uri": "spotify:track:low_pop",
            "popularity": 40,
        },
        {
            "name": "Yesterday",
            "artists": [{"name": "The Beatles"}],
            "uri": "spotify:track:high_pop",
            "popularity": 85,
        },
    ]
    best = matching._best_track(tracks, "The Beatles", "Yesterday")
    assert best["uri"] == "spotify:track:high_pop"


def test_best_artist_excludes_low_confidence_candidates():
    artists = [{"name": "Completely Unrelated Band", "uri": "spotify:artist:x", "popularity": 90}]
    assert matching._best_artist(artists, "The Teskey Brothers") is None


def test_best_artist_picks_exact_match():
    artists = [
        {"name": "Teskey Brothers Tribute Act", "uri": "spotify:artist:tribute", "popularity": 20},
        {"name": "The Teskey Brothers", "uri": "spotify:artist:real", "popularity": 70},
    ]
    best = matching._best_artist(artists, "The Teskey Brothers")
    assert best["uri"] == "spotify:artist:real"


def test_dominance_fallback_plays_a_clear_winner_below_the_floor():
    tracks = [
        {"name": "Completely Different", "artists": [], "uri": "x:2", "popularity": 90},
        {"name": "Yesterday Tonight", "artists": [], "uri": "x:1", "popularity": 10},
    ]
    best, low = matching._best_track_with_confidence(tracks, None, "yestardey")
    assert best["uri"] == "x:1" and low


def test_dominance_fallback_rejects_a_close_group():
    tracks = [
        {"name": "Yesterday's Kids", "artists": [], "uri": "x:1"},
        {"name": "Yesterday Tonight", "artists": [], "uri": "x:2"},
    ]
    best, low = matching._best_track_with_confidence(tracks, None, "yestardey")
    assert (best, low) == (None, False)


def test_dominance_fallback_without_any_candidate_above_the_lower_bar():
    tracks = [{"name": "Completely Different", "artists": [], "uri": "x:1"}]
    assert matching._best_track_with_confidence(tracks, None, "yestardey") == (None, False)


def test_confident_match_is_not_flagged():
    tracks = [{"name": "Yesterday", "artists": [{"name": "The Beatles"}], "uri": "x:1"}]
    best, low = matching._best_track_with_confidence(tracks, "The Beatles", "Yesterday")
    assert best["uri"] == "x:1" and not low


def test_rank_with_confidence_applies_the_dominance_margin():
    items = [{"uri": "x:1"}, {"uri": "x:2"}]
    best, low = matching._rank_with_confidence([(0.62, items[0]), (0.46, items[1])])
    assert best["uri"] == "x:1" and low


def test_dominant_playlist_picks_a_clear_winner():
    playlists = [{"name": "Driving At Night", "uri": "p:1"}, {"name": "Night Driving Mix", "uri": "p:2"}]
    assert matching._dominant_playlist("night driving", playlists)["uri"] == "p:2"


def test_dominant_playlist_prefers_the_unique_favorite():
    playlists = [
        {"name": "Cooking Slowly", "uri": "p:1"},
        {"name": "Cooking Jazz Dinner", "uri": "p:2", "favorite": True},
    ]
    assert matching._dominant_playlist("cooking", playlists)["uri"] == "p:2"


def test_dominant_playlist_leaves_ties_to_the_user():
    playlists = [{"name": "Cooking Slowly", "uri": "p:1"}, {"name": "Cooking Jazz Dinner", "uri": "p:2"}]
    assert matching._dominant_playlist("cooking", playlists) is None


def test_best_semantic_playlist_picks_highest_scoring_above_threshold(monkeypatch):
    playlists = [
        {
            "name": "Kitchen Bangers",
            "description": "cooking songs",
            "uri": "spotify:playlist:kitchen",
        },
        {"name": "Road Trip Mix", "description": "driving songs", "uri": "spotify:playlist:road"},
    ]

    def fake_embed(texts, query=False):
        if query:
            return np.array([[1.0, 0.0]], dtype=np.float32)
        # "Kitchen Bangers" aligns closely with the query vector; "Road Trip
        # Mix" is orthogonal (unrelated).
        return np.array([[0.9, 0.1], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr("core.embeddings.embed", fake_embed)
    best = matching._best_semantic_playlist("something for cooking", playlists)
    assert best["uri"] == "spotify:playlist:kitchen"


def test_best_semantic_playlist_returns_none_below_threshold(monkeypatch):
    playlists = [
        {"name": "Road Trip Mix", "description": "driving songs", "uri": "spotify:playlist:road"}
    ]

    def fake_embed(texts, query=False):
        if query:
            return np.array([[1.0, 0.0]], dtype=np.float32)
        return np.array([[0.0, 1.0]], dtype=np.float32)  # orthogonal -> similarity 0.0

    monkeypatch.setattr("core.embeddings.embed", fake_embed)
    assert matching._best_semantic_playlist("something for cooking", playlists) is None


def test_best_semantic_playlist_degrades_gracefully_on_embedding_failure(monkeypatch):
    def fake_embed(texts, query=False):
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr("core.embeddings.embed", fake_embed)
    playlists = [{"name": "Kitchen Bangers", "uri": "spotify:playlist:kitchen"}]
    assert matching._best_semantic_playlist("something for cooking", playlists) is None


def test_best_semantic_playlist_returns_none_for_empty_inputs():
    assert matching._best_semantic_playlist(None, [{"name": "X", "uri": "y"}]) is None
    assert matching._best_semantic_playlist("some query", []) is None


@pytest.mark.parametrize("query,expected", [
    ("best discovers playlist", "Best Discovers"),
    ("the best discovers playlist", "Best Discovers"),
    ("the best discovers", "Best Discovers"),
    ("my best discovers playlist", "Best Discovers"),
    ("discovers best playlist", None),  # two titles have both words
    ("best discoveries playlist", None),
    ("best discover playlist", None),  # no partial word matches
    ("road trip playlist", "Road Trip Playlist"),
    ("night driving playlist", "Driving At Night"),
])
def test_playlist_word_matching(query, expected):
    playlists = [{"name": title} for title in (
        "2020 discovers", "My Best Discovers 2025", "Best Discovers",
        "Road Trip", "Road Trip Playlist", "Driving At Night",
    )]
    match, _ = matching._match_playlist(query, playlists)
    assert (match or {}).get("name") == expected
