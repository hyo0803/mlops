"""Контракт запроса к API: 10 исходных признаков модели."""
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    geo_lat: float = Field(ge=55.1, le=56.1)
    geo_lon: float = Field(ge=36.8, le=38.2)
    building_type: int = Field(ge=0, le=5)
    object_type: int = Field(ge=1, le=11)
    level: int = Field(ge=1, le=100)
    levels: int = Field(ge=1, le=100)
    rooms: int = Field(ge=0, le=10)
    area: float = Field(gt=10, lt=500)
    kitchen_area: float | None = Field(default=None, gt=0, lt=100)

    @model_validator(mode="after")
    def check_geometry(self):
        if self.level > self.levels:
            raise ValueError("этаж не может быть больше этажности дома")
        if self.kitchen_area is not None and self.kitchen_area >= self.area:
            raise ValueError("площадь кухни должна быть меньше общей площади")
        return self


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[Features] = Field(min_length=1, max_length=1000)
