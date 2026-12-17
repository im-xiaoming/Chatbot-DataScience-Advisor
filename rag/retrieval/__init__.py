__all__ = ['MetadataFilter', 'QdrantSearch']


def __getattr__(name: str):
    if name == 'MetadataFilter':
        from .metadata import MetadataFilter
        return MetadataFilter
    if name == 'QdrantSearch':
        from .filtering import QdrantSearch
        return QdrantSearch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
