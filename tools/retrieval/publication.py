"""Only an explicit published false is excluded."""

DEFAULT_PUBLISHED_ONLY = True
PUBLICATION_POLICY_VERSION = "explicit-false-hidden-v1"


def effective_published(value: bool | None) -> bool:
    return True if value is None else bool(value)
