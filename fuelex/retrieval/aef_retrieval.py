import os
import shutil
import asyncio

from affine import Affine
from obstore.store import S3Store
from zarr.storage import ObjectStore
from zarr.api.asynchronous import open_group

import rioxarray
import xarray as xr

import asyncio
import subprocess
import threading

from tqdm import tqdm
import requests

import numpy as np
import geopandas as gpd
from skimage.transform import resize

import networkx as nx

from pyproj import Transformer

import rasterio as rio
from rasterio import Affine as A
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.windows import Window, from_bounds, bounds

from functools import partial
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED

# from fuelex.utils import DownloadCache

class AEFManager:

    MANIFEST_URL= 'https://data.source.coop/tge-labs/aef/v1/annual/manifest.txt'
    GEOPARQUET_URL = 'https://data.source.coop/tge-labs/aef/v1/annual/aef_index_stac_geoparquet.parquet'

    def __init__(
            self,
            work_dir,
            cache_dir,
            cache_size,
            year=2025,
            dst_crs='EPSG:5070',
            dst_scale=30
    ):
        self.work_dir = work_dir
        self.cache_dir = cache_dir
        self.cache_size = cache_size
        self.year = year
        self.dst_crs = dst_crs
        self.dst_scale = dst_scale
  
        # self.cache = DownloadCache(cache_size=5)

    def check_and_get_manifest(self):
        manifest_file = os.path.join(self.work_dir,'manifest.txt')

        if not os.path.exists(manifest_file):
            r = requests.get(self.MANIFEST_URL)
            chunk_size=512*1024
            with open(manifest_file,'wb') as f:
                total_length = r.headers.get('content-length')
                
                if total_length is None:
                    f.write(r.content)
                else:
                    total_length = int(total_length)
                    bar = tqdm(r.iter_content(chunk_size=chunk_size),desc=self.MANIFEST_URL,total=int(total_length // chunk_size),unit='iB',unit_scale=True,unit_divisor=chunk_size)
                    
                    for chunk in bar:
                        if chunk:
                            f.write(chunk)
                            f.flush()
        else:
            print(f'Manifest found @ {manifest_file}')

    def check_and_get_geoparquet(self):

        parquet_file = os.path.join(self.cache_dir,'aef_index_stac_geoparquet.parquet')

        if not os.path.exists(parquet_file):
            r = requests.get(self.GEOPARQUET_URL)
            chunk_size=512*1024
            with open(parquet_file,'wb') as f:
                total_length = r.headers.get('content-length')
                
                if total_length is None:
                    f.write(r.content)
                else:
                    total_length = int(total_length)
                    bar = tqdm(r.iter_content(chunk_size=chunk_size),desc=self.GEOPARQUET_URL,total=int(total_length // chunk_size),unit='iB',unit_scale=True,unit_divisor=chunk_size)
                    
                    for chunk in bar:
                        if chunk:
                            f.write(chunk)
                            f.flush()
        else:
            print(f'Parquet Index Found @ {parquet_file}')
        aef_parquet_index = gpd.read_parquet(parquet_file)
        return aef_parquet_index

    def pull_aef_sample(self,sample_id,grid_geom,grid_tile,padding=10,write_out=True):
        dst_crs = self.dst_crs
        dst_bounds = grid_geom.geometry.bounds
        dst_left, dst_bottom, dst_right, dst_top = dst_bounds

        outfile_name = f'AEF_{self.year}_Scene{sample_id}.tif'

        dst_transform = A.translation(dst_left - self.dst_scale / 2,dst_top - self.dst_scale / 2) * A.scale(self.dst_scale,-self.dst_scale) 

        # If the sample is contained in a single AEF tile
        if len(grid_tile) == 1:

            aef_fname = grid_tile.iloc[0]['assets']['data']['href'].split('/')[-1]

            with rio.open(self.cache_dir / aef_fname) as src_rst:
                src_transform = src_rst.transform
                src_crs = src_rst.crs
                src_bounds = src_rst.bounds
                src_left,src_bottom,src_right,src_top = src_rst.bounds
                width, height = src_rst.width, src_rst.height
                   
                warp_transform, warp_width, warp_height = calculate_default_transform(
                    src_crs=src_crs,
                    dst_crs=dst_crs,
                    width=width,
                    height=height,
                    resolution=self.dst_scale,
                    left=src_left,
                    bottom=src_bottom,
                    right=src_right,
                    top=src_top
                )
                with WarpedVRT(src_rst,src_crs=src_rst.crs,transform=warp_transform,crs=dst_crs,height=warp_height,width=warp_width,resampling=Resampling.bilinear) as src_warped_rst:
                    left, bottom, right, top = dst_bounds

                    window = from_bounds(
                        left,
                        bottom,
                        right,
                        top,
                        src_warped_rst.transform
                    )

                    sample = src_warped_rst.read(window=window)
        # If we need to combine windows from multiple AEF tiles to construct our sample
        else:

            dst_bounds = grid_geom.geometry.bounds
            dst_left,dst_bottom,dst_right,dst_top = dst_bounds
            final_shape_pixels = int((dst_right - dst_left)  // self.dst_scale)

            sample = np.full((64,final_shape_pixels,final_shape_pixels),-128)


            for idx, tile in grid_tile.iterrows():
                aef_fname = tile['assets']['data']['href'].split('/')[-1]

                with rio.open(self.cache_dir / aef_fname) as src_rst:
                    src_transform = src_rst.transform
                    src_crs = src_rst.crs
                    src_bounds = src_rst.bounds
                    src_left,src_bottom,src_right,src_top = src_rst.bounds
                    width, height = src_rst.width, src_rst.height
                    
                    warp_transform, warp_width, warp_height = calculate_default_transform(
                        src_crs=src_crs,
                        dst_crs=dst_crs,
                        width=width,
                        height=height,
                        resolution=self.dst_scale,
                        left=src_left,
                        bottom=src_bottom,
                        right=src_right,
                        top=src_top
                    )
                    with WarpedVRT(src_rst,transform=warp_transform,crs=dst_crs,height=warp_height,width=warp_width) as src_warped_rst:
                        warped_bounds = src_warped_rst.bounds
                        left, bottom, right, top = dst_bounds

                        full_rst_window = Window(0,0,src_warped_rst.width,src_warped_rst.height)
    
                        window = from_bounds(
                            left,
                            bottom,
                            right,
                            top,
                            src_warped_rst.transform
                        )

                        try: 
                            intersecting_window = window.intersection(full_rst_window)
                            window_left,window_bottom,window_right,window_top = bounds(intersecting_window,src_warped_rst.transform)

                            sample_window =  from_bounds(
                                window_left,
                                window_bottom,
                                window_right,
                                window_top,
                                dst_transform
                            )

                            col_off,row_off = int(sample_window.col_off),int(sample_window.row_off)
                            
                            windowed_sample = src_warped_rst.read(window=intersecting_window)
                            # print(windowed_sample)
                            _, window_h, window_w = windowed_sample.shape
                            print(f'col_off {col_off} | row_off {row_off} | width {window_w} | height {window_h}')
                            print(f'Window Sample Shape: {windowed_sample.shape}')

                            #preserve all true negatives but if any raster has valid values prefer those
                            

                            subsample = sample[:,row_off:row_off+window_h,col_off:col_off+window_w]
                            #correct for small errors in transformation sizing
                            if subsample.shape != windowed_sample.shape:
                                windowed_sample = resize(np.transpose(windowed_sample,(1,2,0)),(subsample.shape[1],subsample.shape[2],subsample.shape[0]))
                                windowed_sample = np.transpose(windowed_sample,(2,0,1))

                            mask = windowed_sample == -128

                            subsample = np.where(mask,subsample,windowed_sample)
                            sample[:,row_off:row_off+window_h,col_off:col_off+window_w] = subsample
                        except:
                            print('Empty window intersection found, subset not assigned')
                        # print(intersecting_window.width,intersecting_window.height)

        c, h, w = sample.shape
        dst_kwargs = {
            'crs':dst_crs,
            'width':w,
            'height':h,
            'count':c,
            'transform':dst_transform,
            'driver':'GTiff',
            'dtype':'int16',
            'nodata':-128
        } 
        if write_out:
            with rio.open(self.work_dir / outfile_name,'w',**dst_kwargs) as dst_rst:
                for i in range(c):
                    dst_rst.write(sample[i],i+1)
        else:
            return sample    


    def cache_aef_tile(self,href):
        dl_link = href['assets']['data']['href'].split('/')
        dl_link.pop(2)
        dl_link = '/'.join(dl_link)
        
        if (self.cache_dir / dl_link.split('/')[-1]).exists():
            print(f'Found cached file')
        else:
            print(f'Initiating download for {dl_link}')
            subprocess.run(['aws','s3','cp', dl_link, self.cache_dir, '--endpoint-url', 'https://data.source.coop','--no-sign-request'])
            print(f'Completing download for {dl_link}')

    def clean_cache(self):
        tif_files = self.cache_dir.glob('*.tiff')

        for file in tif_files:
            try:
                os.remove(file)
            except:
                print(f'Unable to clear {file} from cache')

    def process_cached_group_tiles(self,cc,overlapping_aef_tiles,n_jobs):
        group_aef_tiles = overlapping_aef_tiles[overlapping_aef_tiles['id'].isin(cc)]
        pool = mp.Pool(processes=n_jobs)
        
        combinations = []
        group_sample_ids = group_aef_tiles['sample_id'].unique()
        for sample_id in group_sample_ids:
            sample_geometry = group_aef_tiles[group_aef_tiles.sample_id == sample_id].iloc[0]              
            sample_aef_tiles = group_aef_tiles[group_aef_tiles.sample_id == sample_id]

            element = (sample_id,sample_geometry,sample_aef_tiles)
            combinations.append(element)

        pool.starmap(self.pull_aef_sample,combinations)
        pool.close()

    def cache_connected_group(self,cc,overlapping_aef_tiles):
        group_aef_tiles = overlapping_aef_tiles[overlapping_aef_tiles['id'].isin(cc)]
        for idx, row in group_aef_tiles.iterrows():
            self.cache_aef_tile(row)

    def aef_download_event_loop(self,ccs,overlapping_aef_tiles,n_jobs=1,cleanup=True):
        tile_dl_executor = ThreadPoolExecutor(max_workers=1)
        group_processing_executor = ThreadPoolExecutor(max_workers=1)
        f = partial(
            self.cache_connected_group,
            overlapping_aef_tiles=overlapping_aef_tiles
        )

        g = partial(
            self.process_cached_group_tiles,
            overlapping_aef_tiles=overlapping_aef_tiles,
            n_jobs=n_jobs
        )

        futures = [tile_dl_executor.submit(f,cc) for cc in ccs]

        group_processing_futures = []

        for cc,future in zip(ccs,futures):
            #Await download of cached tiles
            future.result()

            group_processing_futures.append(
                group_processing_executor.submit(
                    g,
                    cc
                )
            )

        results = [future.result() for future in group_processing_futures]

        if cleanup:
            self.clean_cache()

    

    def get_aef_samples(self,grid,n_jobs=1,buffer=300,cleanup=True):
        aef_index = self.check_and_get_geoparquet()
        aef_index = aef_index[aef_index.datetime.dt.year == self.year]

        overlapping_aef_tiles = grid.to_crs(aef_index.crs).sjoin(aef_index[['id','assets','geometry','proj:epsg']],predicate='intersects')
        overlapping_aef_tiles = overlapping_aef_tiles.to_crs(grid.crs)

        sample_ids = overlapping_aef_tiles['sample_id'].unique()
        unique_tiles = overlapping_aef_tiles['id'].unique()
        # required_tile_combinations =  overlapping_aef_tiles['sample_id'].map(lambda x: overlapping_aef_tiles[overlapping_aef_tiles['sample_id'] == x]['id'].values())

        n_tiles = len(unique_tiles)
        dependency_list = grid['sample_id'].map(lambda x:overlapping_aef_tiles[overlapping_aef_tiles['sample_id'] == x]['id'].values)
        dependency_list = [[str(element)for element in arr] for arr in dependency_list.values]
        edge_list = self.build_dependency_graph(dependency_list)
        dependency_graph = nx.Graph(edge_list)
        dependency_graph.remove_edges_from(list(nx.selfloop_edges(dependency_graph)))
        ccs = nx.connected_components(dependency_graph)
        
        groups = []
        cc = next(ccs)
        current_group = [cc]
        group_size = len(cc)

        for cc in ccs:
            new_elements = len(cc)
            if (group_size + new_elements) > self.cache_size:
                groups.append(current_group)
                current_group = [cc]
                group_size = new_elements
            else:            
                group_size = group_size + len(cc)
                current_group.append(cc)
        groups.append(current_group)

        for group in groups:
            self.aef_download_event_loop(
                group, 
                overlapping_aef_tiles,
                n_jobs,
                cleanup
            )

    def build_dependency_graph(self,dependency_list):
        nodes = set(str(element) for arr in dependency_list for element in arr)
        edges  = dict()

        edge_list = {}
        for node in nodes:
            edges[node] = set([node])
            for dependency in dependency_list:
                if (node in dependency) and (len(dependency) != 1):
                    edges[node] = edges[node] | set(dependency)

        edge_list = [(node,edge) for node in nodes for edge in edges[node]]

        return edge_list


def latlon_to_rowcol(lat, lon, transform):
    """Convert lat/lon to row/col using the inverse transform."""
    inv = ~transform
    col, row = inv * (lon, lat)
    return int(row), int(col)


def bbox_to_slices(bbox, transform):
    """Convert a bounding box to row/col slices."""
    minx, miny, maxx, maxy = bbox
    inv = ~transform
    col1, row1 = inv * (minx, maxy)
    col2, row2 = inv * (maxx, miny)
    row_start, row_stop = int(min(row1, row2)), int(max(row1, row2)) + 1
    col_start, col_stop = int(min(col1, col2)), int(max(col1, col2)) + 1
    return slice(row_start, row_stop), slice(col_start, col_stop)


async def fetch_point(embeddings, transform, lat, lon, year=0):
    """Fetch AEF embedding for a single lat/lon point. Returns shape (64,)."""
    row, col = latlon_to_rowcol(lat, lon, transform)
    return await embeddings.getitem((year, slice(None), row, col))


async def fetch_bbox(embeddings, transform, bbox, year=0):
    """Fetch AEF embeddings for a bounding box. Returns shape (64, rows, cols)."""
    row_slice, col_slice = bbox_to_slices(bbox, transform)
    return await embeddings.getitem((year, slice(None), row_slice, col_slice))


async def aef_zarr_retrieval_single_sample(sample_id,geometry,src_crs, dst_file,mode='full',dst_crs='EPSG:5070',dst_scale=30,year=2025):
    print(f'Retriveing Sample {sample_id}')
    crs = src_crs
    minx,miny,maxx,maxy = geometry.bounds

    store = S3Store(
        "us-west-2.opendata.source.coop",
        prefix="tge-labs/aef-mosaic/",
        region="us-west-2",
        skip_signature=True,
    )
    zarr_store = ObjectStore(store, read_only=True)
    root = await open_group(store=zarr_store, mode="r")
    embeddings = await root.get("embeddings")
    transform = Affine(*root.metadata.attributes["spatial:transform"])

    t_web_mercator = Transformer.from_crs(
        crs_from=crs,
        crs_to='EPSG:4326',
        always_xy=True
    )

    left,bottom,right,top = t_web_mercator.transform_bounds(minx,miny,maxx,maxy)
    bbox = [left,bottom,right,top]

    mosaic = await fetch_bbox(embeddings, transform, bbox)

    print('Sample retrieved from server')

    da = xr.DataArray(
        mosaic,
        dims=['bands','y','x']
    )

    da = da.rio.write_crs(crs)
    da = da.rio.set_spatial_dims(x_dim='x',y_dim='y')

    da = da.rio.write_transform(transform)

    reproj_da = da.rio.reproject(dst_crs,resolution=dst_scale,resampling=Resampling.bilinear)

    reproj_da.rio.to_raster(dst_file / f'AEF_{year}_Scene{sample_id}.tif')
    print(f'Sample Stored Succesfully!')

def get_aef_source_coop_zarr(dst_dir,grid,dst_crs='EPSG:5070',dst_scale=30,year=[2025],n_jobs=1):
    data_puller = ThreadPoolExecutor(max_workers=n_jobs)

    src_crs = grid.crs
    
    for year in year:
        f = partial(
            aef_zarr_retrieval_single_sample,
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

            asyncio.run(f(sample_id,geometry))
            # year_futures.append(
            #     data_puller.submit(f,sample_id,geometry)
            # )
        results = [future.result() for future in year_futures]




