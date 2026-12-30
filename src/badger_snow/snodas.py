"""Modeled snow depth at a point from SNODAS (NOAA/NOHRSC, NSIDC dataset G02158).

SNODAS is a daily 1 km snow model that assimilates ground, airborne and satellite
observations. It covers the exact site every day, but it is a model, not a measurement.

Each day is a tar of about 18 MB for the whole country. The server supports byte ranges,
so we walk the tar headers and download only the snow depth layer.

A file is valid at 06:00 UTC on its date, which is 22:00 PST the evening before.
"""

from __future__ import annotations

import gzip
import math
import re
import tarfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import requests

BASE_URL = "https://noaadata.apps.nsidc.org/NOAA/G02158/masked"
DEPTH_CODE = "ssmv11036"
BLOCK = 512
MM_PER_INCH = 25.4

RangeReader = Callable[[int, int], bytes]


class SnodasError(Exception):
    """The depth layer could not be read for this day."""


@dataclass(frozen=True)
class Grid:
    columns: int
    rows: int
    min_x: float
    max_y: float
    step_x: float
    step_y: float
    no_data: int

    @classmethod
    def from_header(cls, text: str) -> Grid:
        def value(name: str) -> float:
            match = re.search(rf"^{name}:\s*(\S+)", text, re.MULTILINE)
            if match is None:
                raise SnodasError(f"header has no {name!r}")
            return float(match[1])

        return cls(
            columns=int(value("Number of columns")),
            rows=int(value("Number of rows")),
            min_x=value("Minimum x-axis coordinate"),
            max_y=value("Maximum y-axis coordinate"),
            step_x=value("X-axis resolution"),
            step_y=value("Y-axis resolution"),
            no_data=int(value("No data value")),
        )

    def index(self, latitude: float, longitude: float) -> int:
        column = math.floor((longitude - self.min_x) / self.step_x)
        row = math.floor((self.max_y - latitude) / self.step_y)
        if not (0 <= column < self.columns and 0 <= row < self.rows):
            raise SnodasError(f"({latitude}, {longitude}) is outside the grid")
        return row * self.columns + column


def tar_url(day: date) -> str:
    return f"{BASE_URL}/{day:%Y}/{day:%m_%b}/SNODAS_{day:%Y%m%d}.tar"


def read_depth_layer(read: RangeReader) -> tuple[str, bytes]:
    """Return the depth layer's header text and raw grid, reading as little as possible."""
    offset = 0
    found: dict[str, bytes] = {}
    while len(found) < 2:
        block = read(offset, BLOCK)
        if len(block) < BLOCK or not block.strip(b"\0"):
            raise SnodasError("the archive has no complete snow depth layer")
        member = tarfile.TarInfo.frombuf(block, "utf-8", "replace")
        offset += BLOCK
        for suffix in (".txt.gz", ".dat.gz"):
            if DEPTH_CODE in member.name and member.name.endswith(suffix):
                found[suffix] = gzip.decompress(read(offset, member.size))
        offset += -(-member.size // BLOCK) * BLOCK
    return found[".txt.gz"].decode("latin-1"), found[".dat.gz"]


def depths_at(header: str, data: bytes, points: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Depth in inches at each named (latitude, longitude); NaN where there is no data."""
    grid = Grid.from_header(header)
    values = np.frombuffer(data, dtype=">i2")
    if values.size != grid.rows * grid.columns:
        raise SnodasError(f"expected {grid.rows * grid.columns} cells, got {values.size}")
    result = {}
    for name, (latitude, longitude) in points.items():
        millimetres = int(values[grid.index(latitude, longitude)])
        result[name] = np.nan if millimetres == grid.no_data else millimetres / MM_PER_INCH
    return result


def fetch(
    session: requests.Session, day: date, points: dict[str, tuple[float, float]]
) -> dict[str, float]:
    url = tar_url(day)

    def read(offset: int, length: int) -> bytes:
        last = offset + length - 1
        response = session.get(url, headers={"Range": f"bytes={offset}-{last}"}, timeout=60)
        if response.status_code == 404:
            raise SnodasError(f"no SNODAS file for {day}")
        response.raise_for_status()
        if response.status_code != 206:
            raise SnodasError("the server ignored the byte range")
        return response.content

    try:
        header, data = read_depth_layer(read)
    except (tarfile.TarError, OSError, EOFError, zlib.error) as error:
        # requests' own exceptions are OSErrors too.
        raise SnodasError(f"could not read {url}: {error}") from error
    return depths_at(header, data, points)
