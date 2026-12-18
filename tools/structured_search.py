"""Bounded public lookups from SerpApi's domain-specific Google engines."""

import re
from datetime import date, datetime, timedelta
from urllib.parse import urlencode

from babel.numbers import get_territory_currencies
from requests import RequestException

from utils import local_time
from utils.locale import household_locale

from ._serpapi import available, failure, public_url, search, sourced_result, text
from .tool_registry import tool

STRUCTURED_TOOLS = {
    "lookup_place_hours", "find_public_events", "find_product_prices", "search_patents", "get_patent_detail",
}
MAX_RESULTS = 3
_PATENT_NUMBER = re.compile(r"[A-Z]{2}\d{4,14}[A-Z]\d?", re.I)
_MARKET = re.compile(r"[A-Z]{2}")


def matching_research_tools(question: str) -> set[str]:
    names = set()
    if re.search(r"\b(?:opening hours|business hours|open now|when .{1,60} (?:open|close)s?)\b", question, re.I):
        names.add("lookup_place_hours")
    if re.search(r"\b(?:events?|concerts?|festivals?|gigs?|what['’]s on)\b", question, re.I):
        names.add("find_public_events")
    if re.search(r"\b(?:shopping|retailers?|price comparison|compare .{1,60} prices?|product offers?)\b", question, re.I):
        names.add("find_product_prices")
    if re.search(r"\bpatents?\b|\bprior art\b", question, re.I):
        names.update(("search_patents", "get_patent_detail"))
    return names


def _rows(value):
    if isinstance(value, list):
        return (item for item in value if isinstance(item, dict))
    return iter(())


def _words(value: str) -> set[str]:
    return set(re.findall(r"\w+", value.casefold()))


@tool(
    description="Google Maps hours and branch addresses. Supply the place name and city; use only listed hours.",
    available=available, thinking_outcome=True,
)
def lookup_place_hours(place: str, city: str) -> str:
    place, city = text(place), text(city)
    place_words, city_words = _words(place), _words(city.split(",")[0])
    if not place_words or not city_words or city.casefold() == "near me":
        return failure("needs_input", "A place name and city are required.")
    try:
        data = search("google_maps", {"type": "search", "q": f"{place}, {city}", "hl": "en"}, fresh=True)
    except (RequestException, ValueError):
        return failure("unavailable", "Google Maps did not return usable results.")

    single = data.get("place_results")
    candidates = [single] if isinstance(single, dict) else _rows(data.get("local_results"))
    sources = []
    for row in candidates:
        name, address = text(row.get("title")), text(row.get("address"))
        if not place_words <= _words(name) or not city_words <= _words(address):
            continue
        current = text(row.get("open_state") or row.get("hours"))
        weekly = row.get("operating_hours") or row.get("hours")
        if isinstance(weekly, list):
            weekly = {key: value for entry in _rows(weekly) for key, value in entry.items()}
        week = {
            day: text(hours, 120) for day, hours in list(weekly.items())[:7]
            if isinstance(day, str) and isinstance(hours, str)
        } if isinstance(weekly, dict) else {}
        if not (current or week):
            continue
        params = {"api": 1, "query": f"{name}, {address}"}
        if place_id := text(row.get("place_id")):
            params["query_place_id"] = place_id
        evidence = "; ".join(filter(None, (
            f"{name}, {address}", current, *(f"{day}: {hours}" for day, hours in week.items()),
        )))
        sources.append({"title": name, "url": "https://www.google.com/maps/search/?" + urlencode(params),
                        "evidence": evidence, "address": address, "open_state": current, "hours": week})
        if len(sources) == MAX_RESULTS:
            break
    return sourced_result("Google Maps", f"{place}, {city}", sources,
                          note="Use the listed address to distinguish branches.", artifact_type="place_hours")


def _event_day(value, window_start: date, window_end: date) -> date | None:
    label = text(value, 32)
    for pattern in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y"):
        try:
            return datetime.strptime(label, pattern).date()
        except ValueError:
            pass
    for year in range(window_start.year, window_end.year + 1):
        for pattern in ("%b %d %Y", "%B %d %Y"):
            try:
                candidate = datetime.strptime(f"{label} {year}", pattern).date()
            except ValueError:
                continue
            if window_start <= candidate <= window_end:
                return candidate
    return None


@tool(
    description="Public Google Events in a city. Optional category and ISO date range; not the user's calendar.",
    available=available, thinking_outcome=True,
)
def find_public_events(city: str, query: str = "", start_date: str = "", end_date: str = "") -> str:
    city, query = text(city), text(query)
    if not city or city.casefold() == "near me":
        return failure("needs_input", "A city is required for public event listings.")
    try:
        start = date.fromisoformat(start_date) if start_date else local_time.today()
        end = date.fromisoformat(end_date) if end_date else start + timedelta(days=0 if start_date else 7)
        if start < local_time.today() or not 0 <= (end - start).days <= 31:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return failure("needs_input", "Choose an upcoming date range of at most 31 days.")
    subject = f"{query or 'public events'} in {city}"
    try:
        data = search("google_events", {"q": f"{subject} {start.isoformat()} to {end.isoformat()}"})
    except (RequestException, ValueError):
        return failure("unavailable", "Google Events did not return usable results.")
    sources = []
    for row in _rows(data.get("events_results")):
        title = text(row.get("title"))
        dates = row.get("date")
        if not title or not isinstance(dates, dict):
            continue
        day = _event_day(dates.get("start_date"), start, end)
        shown = text(dates.get("when"))
        # The search response often omits a year in start_date but retains it in when.
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", shown))
        if day is None or not start <= day <= end or years and str(day.year) not in years:
            continue
        venue = row.get("venue")
        venue_name = text(venue.get("name")) if isinstance(venue, dict) else ""
        address = row.get("address")
        address = ", ".join(filter(None, (text(part) for part in address[:3]))) if isinstance(address, list) else text(address)
        url = public_url(row.get("link")) or next(filter(None, (
            public_url(ticket.get("link")) for ticket in _rows(row.get("ticket_info"))
        )), "")
        if not (venue_name or address) or not url:
            continue
        sources.append({"title": title, "url": url, "event_date": day.isoformat(), "venue": venue_name,
                        "address": address, "evidence": "; ".join(filter(None, (
                            title, day.isoformat(), shown, venue_name, address,
                        )))})
        if len(sources) == MAX_RESULTS:
            break
    return sourced_result("Google Events", subject, sources, artifact_type="event_list",
                          note="Confirm times and tickets with the listing.")


@tool(
    description="Google Shopping listings for a named product. Keep exact variant, seller and displayed price together.",
    available=available, thinking_outcome=True,
)
def find_product_prices(product: str, country: str = "") -> str:
    product = text(product)
    market = (text(country, 3) or household_locale().territory or "US").upper()
    currency = next(iter(get_territory_currencies(market)), "") if _MARKET.fullmatch(market) else ""
    product_words = _words(product)
    if not product_words or not currency:
        return failure("needs_input", "Supply a named product and, optionally, a two-letter market code.")
    try:
        data = search("google_shopping", {"q": product, "gl": market.lower(), "hl": "en", "safe": "active"})
    except (RequestException, ValueError):
        return failure("unavailable", "Google Shopping did not return usable results.")
    sources = []
    for row in _rows(data.get("shopping_results")):
        title, seller, price = text(row.get("title")), text(row.get("source")), text(row.get("price"), 60)
        url = public_url(row.get("link")) or public_url(row.get("product_link"))
        if not (product_words <= _words(title) and seller and price and url):
            continue
        if re.search(r"\b(?:for|compatible with)\b", title, re.I) and not re.search(
            r"\b(?:for|compatible with)\b", product, re.I,
        ):
            continue
        sources.append({"title": title, "url": url, "seller": seller, "listed_price": price,
                        "market_currency": currency, "evidence": f"{title} — {seller}: {price} (market {market}, {currency})."})
        if len(sources) == MAX_RESULTS:
            break
    return sourced_result("Google Shopping", product, sources, artifact_type="product_prices",
                          note="Listed prices only. Verify variant, currency, and checkout total with the seller.")


@tool(
    description="Search Google Patents by topic or publication number; optional country code and earliest filing date.",
    available=available, deep_think_only=True, thinking_outcome=True,
)
def search_patents(query: str, country: str = "", filed_since: str = "") -> str:
    query, country = text(query), text(country, 3).upper()
    params = {"q": query, "num": 10}
    try:
        if not query or country and not _MARKET.fullmatch(country):
            raise ValueError
        if country:
            params["country"] = country
        if filed_since:
            filed_since = date.fromisoformat(filed_since).isoformat()
            params["after"] = "filing:" + filed_since.replace("-", "")
    except (TypeError, ValueError):
        return failure("needs_input", "Supply a patent topic and optional two-letter country or YYYY-MM-DD filing cutoff.")
    try:
        data = search("google_patents", params)
    except (RequestException, ValueError):
        return failure("unavailable", "Google Patents did not return usable search results.")
    sources = []
    for row in _rows(data.get("organic_results")):
        title, number = text(row.get("title")), text(row.get("publication_number"), 30)
        filing, publication = text(row.get("filing_date"), 10), text(row.get("publication_date"), 10)
        if not (title and _PATENT_NUMBER.fullmatch(number)) or country and not number.upper().startswith(country):
            continue
        try:
            if filed_since and date.fromisoformat(filing) < date.fromisoformat(filed_since):
                continue
        except ValueError:
            continue
        url = f"https://patents.google.com/patent/{number}"
        snippet = text(row.get("snippet"), 400)
        sources.append({"title": f"{number}: {title}", "url": url, "publication_number": number,
                        "filing_date": filing, "publication_date": publication, "evidence": (
                            f"{number}: {title}. Filed: {filing or 'not listed'}. "
                            f"Published: {publication or 'not listed'}. {snippet}"
                        )})
        if len(sources) == MAX_RESULTS:
            break
    return sourced_result("Google Patents", query, sources,
                          note="Search results are not an exhaustive patent or legal-status determination.")


@tool(
    description="Read a Google Patents abstract, filing date and selected claims by publication number.",
    available=available, deep_think_only=True, thinking_outcome=True,
)
def get_patent_detail(publication_number: str) -> str:
    number = text(publication_number, 30).upper()
    if not _PATENT_NUMBER.fullmatch(number):
        return failure("needs_input", "Supply a patent publication number, such as US11734097B1.")
    try:
        data = search("google_patents_details", {"patent_id": f"patent/{number}/en"})
    except (RequestException, ValueError):
        return failure("unavailable", "Google Patents did not return usable details.")
    title = text(data.get("title"))
    if text(data.get("publication_number")).upper() != number or not title:
        return failure("rejected", "The returned patent did not match the supplied publication number.")
    filing, publication = text(data.get("filing_date"), 10), text(data.get("publication_date"), 10)
    abstract = text(data.get("abstract"), 600)
    claims = data.get("claims")
    claims = " ".join(text(claim, 300) for claim in claims[:2]) if isinstance(claims, list) else ""
    return sourced_result("Google Patents", number, [{
        "title": f"{number}: {title}", "url": f"https://patents.google.com/patent/{number}",
        "publication_number": number, "filing_date": filing, "publication_date": publication,
        "evidence": (f"{number}: {title}. Filed: {filing or 'not listed'}. Published: {publication or 'not listed'}. "
                     f"Abstract excerpt: {abstract or 'not listed'}. Selected claim excerpts: {claims or 'not listed'}."),
    }])
