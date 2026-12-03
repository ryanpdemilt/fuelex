import os
import sys

import pathlib
from pathlib import Path

import pandas as pd
import geopandas as gpd

from rich import print

from fuelex.utils import partition, union

def sample_images_from_geo_by_key(dataset_name,geodf,key_name,spatial_size_pixels,spatial_gsd,n_sample_ims=None,out_file='./data',groups=None,dst_crs=None,splits=None,split_sizes=None,seed=2000):
    spatial_size = spatial_size_pixels*spatial_gsd
    # try:
    #     if isinstance(geo_file,str) and geo_file.split('.') == 'parquet':
    #         geodf = gpd.read_parquet(geo_file)
    #     else:
    #         geodf = gpd.read_file(geo_file)
        
    # except:
    #     print(f'[red]Error[\red]: Unable to read file @ {geo_file}')

    if not key_name in geodf.columns:
        print(f'[red]Error[\red]: {key_name} not found in geometry groups')

    if not groups:
        groups = list(geodf[key_name].unique())

    if dst_crs:
        geodf = geodf.to_crs(dst_crs)

    sample_groups = []

    for group in groups:
        geometry_group = geodf[geodf[key_name].astype(str) == group]

        print(group)
        grid = partition_geometry_group(
            geometry_group=geometry_group,
            n_sample_ims =n_sample_ims,
            spatial_size=spatial_size,
            seed=seed
        )
        grid = grid.set_crs(geodf.crs)
        grid['group'] = group
        grid['sample_id'] = grid.index

        sample_groups.append(grid)

    final_sample = pd.concat(sample_groups,ignore_index=True)
    final_sample = gpd.GeoDataFrame(final_sample,geometry=final_sample.geometry,crs=sample_groups[0].crs)

    if not splits:
        out_filename = Path(out_file) / f'{dataset_name}_{key_name}_sampling_{spatial_size_pixels}px_{n_sample_ims}im.geojson'
        final_sample.to_file(out_filename,driver='GeoJSON')
    else:
        assert (sum(split_sizes) == 1) and (len(splits) == len(split_sizes))

        split_relative_pcts = []
        for i, pct in enumerate(split_sizes):
            if i == 0:
                split_relative_pcts.append(pct)
            else:
                adjusted_split = pct / (1 -(sum(split_sizes[:i])))
                split_relative_pcts.append(adjusted_split)


        split_dfs = []
        for split_prefix, split_size in zip(splits,split_relative_pcts):
            split = final_sample.groupby('group').sample(frac=split_size,random_state=seed)
            split['split'] = split_prefix

            final_sample = final_sample.drop(split.index)
            split_dfs.append(split)

        out_df = pd.concat(split_dfs)
        if n_sample_ims is not None:
            out_filename = Path(out_file) / f'{dataset_name}_{key_name}_sampling_{spatial_size_pixels}px_{n_sample_ims}im.geojson'
        else:
            out_filename = Path(out_file) / f'{dataset_name}_{key_name}_sampling_{spatial_size_pixels}px.geojson'
        out_df.to_file(out_filename,driver='GeoJSON')
    return out_filename


def partition_geometry_group(geometry_group,spatial_size,n_sample_ims,seed):
    ugeo = union(geometry_group.geometry)

    grid = gpd.GeoSeries(partition(ugeo.iloc[0],spatial_size))

    if n_sample_ims is not None:
        grid = grid.sample(n=n_sample_ims,random_state=seed)

    print(len(grid))
    grid = gpd.GeoDataFrame(geometry=grid)

    return grid

    