"""The read-only Home Assistant tools every household research path shares.

Deep Think's home-only reporter (``core/deep_think.py``) and the proactive
investigation engine (``core/proactive.py``) draw from this set, so a
household question is answered from the same data checks whichever path
raised it. Names are matched against what is actually registered at run
time; unregistered tools are simply ignored by both consumers.
"""

HOME_DATA_TOOLS = frozenset({
    "get_home_overview",
    "get_energy_overview",
    "get_security_overview",
    "list_entities_in_area",
    "get_entity_history",
    "get_area_measurement_history",
})

# Chart artifacts a finding's card may embed: bounded Home Assistant
# timelines the dashboard already knows how to render.
CHART_ARTIFACT_TYPES = frozenset({"temperature_history", "light_history"})
