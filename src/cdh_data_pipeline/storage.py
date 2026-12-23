"""Object-store access and raster loading."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rioxarray as rxr
import xarray as xr
from obstore.fsspec import FsspecStore
from obstore.store import LocalStore, from_url

from cdh_data_pipeline.recipe import log


def open_store(url):
    """Return an obstore store for a local path or URL."""
    return from_url(url) if "://" in url else LocalStore(url, mkdir=True)


def open_fs(url):
    """Return an fsspec filesystem for a local path or URL, for pyarrow writers."""
    return FsspecStore(url.split("://")[0] if "://" in url else "file")


def clear_store(store):
    """Delete all keys from an obstore store."""
    for batch in store.list():
        paths = [meta["path"] for meta in batch]
        if paths:
            store.delete(paths)


# S3 stores whatever Content-Type the uploader sends, and obstore sends none.
# VRTs get "attachment" so browsers download them instead of rendering the XML.
_ATTRS = {
    ".json": {"Content-Type": "application/json"},
    ".vrt": {"Content-Type": "application/xml", "Content-Disposition": "attachment"},
    ".gpkg": {"Content-Type": "application/geopackage+sqlite3"},
    ".tif": {
        "Content-Type": "image/tiff; application=geotiff; profile=cloud-optimized"
    },
}


def put_bytes(url, data):
    """Write bytes to a local path or object-store URL, with a Content-Type by suffix."""
    prefix, _, name = url.rpartition("/")
    # LocalStore raises NotImplementedError on any attributes
    attrs = _ATTRS.get(Path(name).suffix) if "://" in url else None
    open_store(prefix or ".").put(name, data, attributes=attrs)


def write_json(url, data):
    """Write a dict as JSON to a local path or object-store URL."""
    put_bytes(url, json.dumps(data, indent=2).encode())
    log.info("wrote %s", url)


def put_file(url, path):
    """Upload a local file to a local path or object-store URL."""
    put_bytes(url, Path(path).read_bytes())


def upload_dir(src, url, *, workers=16):
    """Make ``url`` match the local directory ``src``, uploading only changed files.

    zarr.json files go last, so new metadata never points at chunks not yet up.
    """
    src = Path(src)
    # Extra remote files are deleted: only sync onto a copy of this directory.
    if url.rstrip("/").rsplit("/", 1)[-1] != src.name:
        raise ValueError(f"{url} does not end in {src.name}; refusing to sync")
    store = open_store(url)
    # S3's ETag is the MD5 of any object uploaded in one part.
    remote = {m["path"]: m["e_tag"].strip('"') for batch in store.list() for m in batch}
    local = {p.relative_to(src).as_posix(): p for p in src.rglob("*") if p.is_file()}

    def put(key):
        path = local[key]
        if remote.get(key) == hashlib.md5(path.read_bytes()).hexdigest():
            return 0
        store.put(key, path)
        return 1

    with ThreadPoolExecutor(workers) as pool:
        n = sum(pool.map(put, [k for k in local if not k.endswith("zarr.json")]))
        n += sum(pool.map(put, [k for k in local if k.endswith("zarr.json")]))
    if gone := [k for k in remote if k not in local]:
        store.delete(gone)
    log.info("synced %s (%d of %d files uploaded)", url, n, len(local))


def open_raster(url, name=None, *, chunks=None, lock=None):
    """Read a raster as float32, nodata as NaN, attrs cleared.

    Single-band rasters drop the ``band`` dim; multi-band keep it (numbered 1..N).
    ``chunks=None`` loads eagerly; ``chunks=-1`` keeps it lazy as one dask chunk.
    ``lock=False`` lets dask threads read in parallel, each with its own file
    handle. The default lock serialises every read in the process.
    """
    da = rxr.open_rasterio(url, masked=True, chunks=chunks, lock=lock)
    assert isinstance(da, xr.DataArray)
    if "band" in da.dims and da.sizes["band"] == 1:
        da = da.squeeze("band", drop=True)
    da = da.astype("float32")
    da.attrs.clear()
    return da.rename(name) if name else da
