from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .injection import Injection

__all__ = [
    'Injection'
]


def __getattr__(name: str):
    if name == 'Injection':
        from .injection import Injection

        return Injection
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
