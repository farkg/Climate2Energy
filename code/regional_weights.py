# -*- coding: utf-8 -*-
"""
Created on Mon May 11 10:48:56 2026

@author: farkg
"""

import geopandas as gpd
import pandas as pd
import salem
import xarray as xr
import numpy as np

from compute_demand import remap_to_CESM2
from country_average import cut_out_regions
import rioxarray




def build_country_region_mapping(nuts_level=3):
    """
    Build dictionary:
        {
            "Switzerland": ["CH011", "CH012", ...],
            ...
        }
    based on NUTS shapefile.
    """

    nuts = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2024_4326.gpkg")
    nuts16 = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2016_4326.gpkg")
    nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
    nuts = gpd.pd.concat([nuts, nutsUK])
    nuts = nuts[nuts["LEVL_CODE"] == nuts_level]
    
    mapping = {}
    for country in nuts["CNTR_CODE"].unique():
        tmp = nuts[nuts["CNTR_CODE"] == country]
        mapping[country] = tmp["NUTS_ID"].to_list()
    return mapping


def compute_region_population_density(nuts_level=3):
    """
    Compute population density on CESM grid per NUTS region.

    Output:
        xarray Dataset with dimensions:
            region, lat, lon

    Values:
        population inside region per CESM gridcell
    """
    nuts = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2024_4326.gpkg")
    nuts16 = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2016_4326.gpkg")
    nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
    nuts = gpd.pd.concat([nuts, nutsUK])
    nuts = nuts[nuts["LEVL_CODE"] == nuts_level]
    
    ds_pop = rioxarray.open_rasterio("C:\_ETH\MSc\Masterthesis\data\gpw-v4-population-density-rev11_2015_30_sec_tif\gpw_v4_population_density_rev11_2015_30_sec.tif")
    # remove band dimension
    ds_pop = ds_pop.squeeze(drop=True)
    # rename coords to match workflow
    ds_pop = ds_pop.rename({
        "x": "longitude",
        "y": "latitude"
    })
    # subset Europe
    ds_pop = ds_pop.sel(
        longitude=slice(-15, 50),
        latitude=slice(75, 30)
    )
    # nodata should be nan instead of -1e38
    ds_pop = ds_pop.where(ds_pop > -1e30)
    
    # plot population data
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(figsize=(12, 8))
    # ds_pop.plot(ax=ax, robust=True)
    # nuts.boundary.plot(
    #     ax=ax,
    #     linewidth=0.3,
    #     color="red"
    # )
    # plt.title("Population density + NUTS boundaries")
    # plt.show()
    
    # convert DataArray -> Dataset
    ds_pop = ds_pop.to_dataset(name="population_density")
    
    ## old data no longer available in this format
    # ds_pop = xr.open_dataset("../inputs/gpw_v4_population_density_adjusted_rev11_2pt5_min.nc")
    # ds_pop = ds_pop.sel(longitude=slice(-15, 50),latitude=slice(75, 30),)
    # #var_name = "UN WPP-Adjusted Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 2.5 arc-minutes"
    # ds_pop = ds_pop.isel(raster=3, drop=True)

    

    ds_list = []
    for _, row in nuts.iterrows():
        region = row["NUTS_ID"]
        #print(region)
        ds_region = ds_pop.salem.roi(geometry=row.geometry,all_touched=True)
        # remap conservatively to CESM grid
        ds_region = remap_to_CESM2(ds_region)
    
        # skip empty regions
        if ds_region.to_array().isnull().all():
            continue

        ds_region = ds_region.expand_dims(
            {"region": [region]}
        )
        ds_list.append(ds_region)

    ds_regions = xr.concat(ds_list, dim="region")
    return ds_regions


def compute_region_cell_weights(nuts_level=3):
    """
    Compute weights:
        weight(region, lat, lon)
    such that:
        sum(weights over regions in a country) = 1
    inside each populated CESM cell.
    """

    ds_regions = compute_region_population_density(nuts_level=nuts_level)
    var_name = "UN WPP-Adjusted Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 2.5 arc-minutes"

    mapping = build_country_region_mapping(nuts_level=nuts_level)

    ds_weights_list = []
    for country, regions in mapping.items():
        # only keep regions that exist
        regions_existing = [
            r for r in regions
            if r in ds_regions.region.values
        ]
        if len(regions_existing) == 0:
            continue

        tmp = ds_regions.sel(region=regions_existing)
        total_pop = tmp[var_name].sum(dim="region")
        weights = tmp[var_name] / total_pop
        # fill nan from zero-population cells
        weights = weights.fillna(0)
        ds_tmp = weights.to_dataset(name="weight")
        ds_weights_list.append(ds_tmp)
        
    ds_weights = xr.concat(ds_weights_list,dim="region")


    for country, regions in mapping.items():
        regions_existing = [
            r for r in regions
            if r in ds_weights.region.values
        ]
        if len(regions_existing) == 0:
            continue

        tmp = ds_weights.sel(region=regions_existing)
        check = tmp["weight"].sum(dim="region")
        populated = check.where(check > 0)

        assert np.allclose(
            populated.values[np.isfinite(populated.values)],
            1,
            atol=1e-4,
        )

    return ds_weights


def build_weight_lookup(ds_weights):
    """
    Create fast dictionary lookup:
        lookup[(country, ilat, ilon)]
    returns:
        {
            region1: weight1,
            region2: weight2,
            ...
        }
    """
    lookup = {}
    for region in ds_weights.region.values:
        country_code = region[:2]
        tmp = ds_weights.sel(region=region)
        lat_idxs, lon_idxs = np.where(
            tmp["weight"].values > 0
        )
        for ilat, ilon in zip(lat_idxs, lon_idxs):
            weight = tmp["weight"].values[ilat, ilon]
            key = (country_code, ilat, ilon)
            if key not in lookup:
                lookup[key] = {}
            lookup[key][region] = weight
    return lookup