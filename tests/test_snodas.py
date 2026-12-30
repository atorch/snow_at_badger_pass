import gzip
import io
import tarfile
from datetime import date

import numpy as np
import pytest
import requests

from badger_snow import snodas

HEADER = """\
Number of columns: 4
Number of rows: 3
No data value: -9999.00000000000
Minimum x-axis coordinate: -120.000000000000
Maximum y-axis coordinate: 38.0000000000000
X-axis resolution: 0.50000000000000
Y-axis resolution: 0.50000000000000
"""
GRID = np.array([[0, 1, 2, 3], [10, 254, 12, 13], [20, 21, -9999, 23]], dtype=">i2")


def archive(codes, header=HEADER):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for code, grid in codes.items():
            for suffix, body in ((".dat.gz", grid.tobytes()), (".txt.gz", header.encode())):
                body = gzip.compress(body)
                info = tarfile.TarInfo(f"us_{code}tS__T0001TTNATS2026123005HP001{suffix}")
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


def test_reads_only_the_depth_layer():
    noise = np.random.default_rng(0).integers(0, 9999, 50_000).astype(">i2")
    blob = archive({"ssmv11034": noise, "ssmv11036": GRID})
    downloaded = 0

    def read(offset, length):
        nonlocal downloaded
        downloaded += length
        return blob[offset : offset + length]

    header, data = snodas.read_depth_layer(read)
    assert header == HEADER
    assert data == GRID.tobytes()
    assert downloaded < len(blob) / 10


def test_archive_without_depth_is_an_error():
    blob = archive({"ssmv11034": GRID})
    with pytest.raises(snodas.SnodasError):
        snodas.read_depth_layer(lambda offset, length: blob[offset : offset + length])


def test_depth_at_a_point_is_converted_to_inches():
    depths = snodas.depths_at(
        HEADER, GRID.tobytes(), {"snow": (37.3, -119.3), "corner": (37.9, -119.9)}
    )
    assert depths == {"snow": 10.0, "corner": 0.0}


def test_no_data_is_nan():
    assert np.isnan(snodas.depths_at(HEADER, GRID.tobytes(), {"x": (36.7, -118.7)})["x"])


@pytest.mark.parametrize("point", [(38.1, -119.9), (36.4, -119.9), (37.9, -120.1), (37.9, -117.9)])
def test_point_just_outside_the_grid_is_an_error(point):
    with pytest.raises(snodas.SnodasError):
        snodas.depths_at(HEADER, GRID.tobytes(), {"x": point})


class FakeSession:
    def __init__(self, blob):
        self.blob = blob

    def get(self, url, headers, timeout):
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        response = requests.Response()
        response.status_code = 206
        response._content = self.blob[first : last + 1]
        return response


def test_fetch_reads_a_day():
    session = FakeSession(archive({"ssmv11036": GRID}))
    assert snodas.fetch(session, date(2026, 12, 30), {"x": (37.3, -119.3)}) == {"x": 10.0}


def test_corrupt_archives_are_reported_as_snodas_errors():
    bad_header = b"garbage!" * 200
    bad_gzip = bytearray(archive({"ssmv11036": GRID}))
    bad_gzip[snodas.BLOCK : snodas.BLOCK + 20] = b"x" * 20
    bad_number = archive({"ssmv11036": GRID}, HEADER.replace("rows: 3", "rows: three"))
    for blob in (bad_header, bytes(bad_gzip), bad_number):
        with pytest.raises(snodas.SnodasError):
            snodas.fetch(FakeSession(blob), date(2026, 12, 30), {"x": (37.3, -119.3)})


def test_tar_url():
    assert snodas.tar_url(date(2026, 12, 3)).endswith("/2026/12_Dec/SNODAS_20261203.tar")
