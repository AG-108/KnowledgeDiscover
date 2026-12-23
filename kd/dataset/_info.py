"""Dataset descriptions and source attribution."""

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional


@dataclass
class DatasetInfo:
    description: str = ""
    citation: str = ""
    homepage: str = ""
    license: str = ""
    author: Optional[str] = ""
    keywords: Optional[list] = field(default_factory=list)
    version: Optional[str] = ""

    def __post_init__(self):
        if isinstance(self.keywords, str):
            self.keywords = [kw.strip() for kw in self.keywords.split(",")]
        elif self.keywords is None:
            self.keywords = []

    @classmethod
    def from_dict(cls, dataset_info_dict: dict) -> "DatasetInfo":
        """Ignore keys outside the metadata schema."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dataset_info_dict.items() if k in names})

    def load_descr(self, descr_file_name, *, encoding="utf-8"):
        path = Path(descr_file_name)
        if not path.exists():
            raise FileNotFoundError(
                f"Description file '{descr_file_name}' not found at the specified path."
            )
        return path.read_text(encoding=encoding)

    def copy(self) -> "DatasetInfo":
        return self.__class__(**{k: copy.deepcopy(v) for k, v in vars(self).items()})

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{key}'")
            setattr(self, key, value)

    def to_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:
        return (
            f"DatasetInfo(description={self.description}, citation={self.citation}, homepage={self.homepage}, "
            f"license={self.license}, author={self.author}, keywords={self.keywords}, version={self.version})"
        )

    def __eq__(self, other) -> bool:
        return isinstance(other, DatasetInfo) and self.to_dict() == other.to_dict()
