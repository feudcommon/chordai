"""Minimal stand-ins for the Helpdesk's app.core modules."""
import logging


class ValidationFailedError(ValueError):
    pass


class EmbeddingModelError(RuntimeError):
    pass


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
