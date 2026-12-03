import numpy as np
import zarr
from obstore.store import S3Store
from pyproj import Transformer

import rasterio as rio
from rasterio.transform import from_origin
from rasterio.enums import Resampling
import xarray as xr

from functools import partial
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED



STORE_URL = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"

zarr.config.set({"array.sharding_coalesce_max_gap_bytes": 0})

def get_olmo_source_coop(dst_dir,grid,dst_crs='EPSG:5070',dst_scale=30,year=[2025],n_jobs=1):
    data_puller = ThreadPoolExecutor(max_workers=n_jobs)

    src_crs = grid.crs

    for year in year:
        f = partial(
            olmo_earth_retrieve_sample,
            src_crs=src_crs,
            dst_file=dst_dir,
            dst_crs=dst_crs,
            dst_scale=dst_scale,
            year=year
        )
        year_futures = []
        for i in range(len(grid)):
            sample = grid.iloc[i]
            sample_id = sample.sample_id
            geometry = sample.geometry

            f(sample_id,geometry)

            year_futures.append(
                data_puller.submit(f,sample_id,geometry)
            )
        results = [future.result() for future in year_futures]



def olmo_earth_retrieve_sample(sample_id,geometry,dst_file,src_crs,mode='full',dst_crs='EPSG:5070',dst_scale=30,year=2025):

    print(f'Retriveing Sample {sample_id}')
    crs = src_crs
    minx,miny,maxx,maxy = geometry.bounds

    s3 = S3Store.from_url(STORE_URL, endpoint="https://data.source.coop", skip_signature=True)
    store = zarr.storage.ObjectStore(s3, read_only=True)
    root = zarr.open_group(store, mode="r")

    minx,miny,maxx,maxy = geometry.bounds

    t_web_mercator = Transformer.from_crs(
        crs_from=crs,
        crs_to='EPSG:4326',
        always_xy=True
    )
    lon, lat = t_web_mercator.transform(minx,miny)
    lon_2,lat_2 = t_web_mercator.transform(maxx,maxy)\
    
    zone = root[f"utm{int((lon + 180) // 6) + 1:02d}"]
    ds = xr.open_zarr(store, group=zone.path)

    transformer = Transformer.from_crs(crs,ds.attrs['proj:code'], always_xy=True)
    x, y = transformer.transform(minx,miny)
    x_2,y_2 = transformer.transform(maxx,maxy)

    window = ds["embeddings"].sel(time=year, x=slice(x, x_2), y=slice(y_2,y))
    print('Sample retrieved from server')


    #set appropriate transform and reproject
    window = window.rio.write_crs(ds.attrs['proj:code'])
    a, b, c, d, e, f = zone.attrs["spatial:transform"]
    window = window.rio.set_spatial_dims(x_dim='x',y_dim='y')

    tr = from_origin(c,f,a,e)

    window = window.rio.write_transform(tr)
    reproj_window = window.rio.reproject(dst_crs,resolution=dst_scale,resampling=Resampling.bilinear)

    if mode == 'half':
        reproj_window = reproj_window.sel(band=slice(0,64))
    
    reproj_window.rio.to_raster(dst_file / f'OLMO_{year}_Scene{sample_id}.tif')

    print(f'Sample Stored Succesfully!')