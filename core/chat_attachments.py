from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChatImage:
    filename: str
    media_type: str
    data_url: str = field(repr=False)


class ImageTurnBusy(RuntimeError):
    """Another turn already owns the assistant."""
