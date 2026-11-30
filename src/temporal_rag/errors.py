"""Domain errors mapped to HTTP responses at the API boundary."""


class TemporalRAGError(Exception):
    """Base error for expected engine failures."""


class InvalidInterval(TemporalRAGError):
    """A validity window is empty or inverted."""


class TemporalOrderError(TemporalRAGError):
    """A new belief tried to supersede a row ingested later than itself."""


class DocumentExists(TemporalRAGError):
    """A document id was ingested already. Callers may treat this as idempotent."""
