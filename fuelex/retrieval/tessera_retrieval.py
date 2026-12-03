from pathlib import Path

import pandas as pd
import numpy as np
import zarr
from obstore.store import S3Store
from pyproj import Transformer
from geotessera import GeoTesseraZarr

import geopandas as gpd

import rasterio as rio
from rasterio.enums import Resampling
import rioxarray
import xarray as xr

import matplotlib.pyplot as plt

from functools import partial
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED

def get_tessera_embeddings(dst_dir,grid,dst_crs='EPSG:5070',dst_scale=30,year=[2025],n_jobs=1):
    data_puller = ThreadPoolExecutor(max_workers=n_jobs)

    src_crs = grid.crs
    
    for year in year:
        f = partial(
            get_single_tessera_embed,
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
        #     year_futures.append(
        #         data_puller.submit(f,sample_id,geometry)
        #     )
        # results = [future.result() for future in year_futures]

def get_single_tessera_embed(sample_id,geometry,dst_file,src_crs,dst_crs='EPSG:5070',dst_scale=30,year=2025,mode='region',buffer=None):

    print(f'Retriveing Sample {sample_id}')

    crs = src_crs
    minx,miny,maxx,maxy = geometry.bounds

    gt = GeoTesseraZarr()

    t_wgs84 = Transformer.from_crs(
        crs_from=crs,
        crs_to='WGS84',
        always_xy=True
    )

    minx_wgs, miny_wgs = t_wgs84.transform(minx,miny)
    maxx_wgs, maxy_wgs = t_wgs84.transform(maxx,maxy)

    bbox = (minx_wgs,miny_wgs,maxx_wgs,maxy_wgs)
    mosaic, transform, crs = gt.read_region(bbox,year=year)

    print('Sample retrieved from server')

    da = xr.DataArray(
        np.transpose(mosaic,axes=(2,1,0)),
        dims=['bands','y','x']
    )

    da = da.rio.write_crs(crs)
    da = da.rio.set_spatial_dims(x_dim='x',y_dim='y')

    da = da.rio.write_transform(transform)

    reproj_da = da.rio.reproject(dst_crs,resolution=dst_scale,resampling=Resampling.bilinear)

    reproj_da.rio.to_raster(dst_file / f'TESSERA_{year}_Scene{sample_id}.tif')

    print(f'Sample Stored Succesfully!')