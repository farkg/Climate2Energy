# -*- coding: utf-8 -*-
"""
Created on Tue May  5 15:29:08 2026

@author: farkg
"""

import datetime as dt
import glob
import os

import cftime
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import minimize
from tqdm import tqdm

from utils import (
    zero_mean_longitudes,
    select_Europe,
    get_time_range,
    CESM2_REALIZATION_DICT,
    get_output_path,
)

# added:
from conversion_to_hydro import *
import geopandas as gpd


def weighted_aggregation(ds_discharge, tech, nuts_level):
    """    
    scenario = "SSP370", realization = "A", "B", or "C" it includes years from 2080-2100
    Aggregates the discharge data to NUTS level, using the df_complete from (JRC data, ERA5 data & entsoe data analysis already conducted)
    Requires additional nuts_level input: 0, 1, 2, or 3
    NEW: RETURN transferred -> transferred[] -> transferred.append(transferred_region) -> transferred_region=timeseries of GWh generation with tech in region 
                            -> transferred = xr.DataArray(data=transferred,dims=["region", "time"],coords=dict(region=discharge.region,time=discharge.time,),).to_dataset(name=f"{tech}_GWh")
    """

    # Create a dataset with the normalized installed capacity of ror power plants per country
    lat = ds_discharge.lat.values
    lon = ds_discharge.lon.values
    lat_edge = (lat[:-1] + lat[1:]) / 2
    lon_edge = (lon[:-1] + lon[1:]) / 2
    lon_edge = np.insert(lon_edge, 0, -1000)
    lon_edge = np.append(lon_edge, 1000)
    lat_edge = np.insert(lat_edge, 0, 0)
    lat_edge = np.append(lat_edge, 1000)

    """
    so far just hdam
    
    for HROR get csv with qi, P.cap, coords, Nuts IDs. "C:\_ETH\MSc\Masterthesis\data\hydro\Run of River modelling extended\results\JRC_HROR_clean.csv"
    write function to get energy in GWh not just MW, and create map per region with plants, such that a piecewise function directly describes total energy from gridbox-discharge, and evaluate energy per region.
    
    """
    type_code = ["HDAM"]
    
    if nuts_level==3:
        nuts_level=""
    
    """
    import df_complete & nuts
    """
    df_complete_hdam_filepath = "C:\_ETH\MSc\Masterthesis\data\python\output_HDAM_regression_by_country_clean\JRC_HDAM_complete_with_d2e_70pct_with_NUTS_ID.csv"
    df_complete_hdam = pd.read_csv(df_complete_hdam_filepath)
    regions = f"NUTS{nuts_level}_ID"
    regions_list = df_complete_hdam[regions].unique().tolist()
    
    nuts = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2024_4326.gpkg")
    nuts16 = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2016_4326.gpkg")
    nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
    nuts = gpd.pd.concat([nuts, nutsUK])
    region_name_list = [nuts.loc[nuts["NUTS_ID"] == reg, "NAME_LATN"].iloc[0] for reg in regions_list]
    #region_name_list = [nuts["NAME_LATN"].loc[nuts["NUTS_ID"]==reg] for reg in regions_list]
    
    # Create the dataset
    ds_R = xr.Dataset(
        data_vars=dict(
            aggregated_d2e=(
                ["lat", "lon", "region"],
                np.zeros((len(lat), len(lon), len(region_name_list))),
            ),
        ),
        coords=dict(region=region_name_list, lat=lat, lon=lon),
        attrs=dict(description="d2e hydro (per region)"),
    )

    # Fill the dataset
    for region_code, region_name in zip(regions_list, region_name_list):
        D2E_JRC = np.zeros((len(lat), len(lon)))
        for ii in range(len(lon)):
            for jj in range(len(lat)):
                D2E_JRC[jj, ii] = df_complete_hdam["d2e [MWh/m3]"][
                    (df_complete_hdam["type"].isin(type_code))  # correct technologie
                    & (
                        df_complete_hdam[regions] == region_code
                    )  # belongs to correct region
                    & (
                        lon_edge[ii] < df_complete_hdam["lon"]
                    )  # this and next 3 lines: lies within the currently considered grid box
                    & (df_complete_hdam["lon"] < lon_edge[ii + 1])
                    & (lat_edge[jj] < df_complete_hdam["lat"])
                    & (df_complete_hdam["lat"] < lat_edge[jj + 1])
                ].sum()
        ds_R.aggregated_d2e.loc[{"region": region_name}] = (D2E_JRC[:, :])
        
    # Calculate the energy per region
    ds_energy = []
    for region in region_name_list:
        ds = (ds_R.aggregated_d2e.sel(region=region) * ds_discharge.discharge).sum(("lat", "lon"))/1000 # units: MWh -> GWh
        ds_energy.append(ds)
    ds_energy = xr.concat(ds_energy, dim="region")
    ds_energy = ds_energy.to_dataset(name="energy").energy # does that .energy work?
    #ds_energy = ds_energy.to_dataset(name=f"{tech}_GWh") # ds_energy is already = transferred, just adjust the name
    
    ##transferred_region = GWh time series in region (ds_energy)
    transferred = []
    for region in region_name_list:
        transferred.append(ds_energy.sel(region=region).values)
    transferred = xr.DataArray(
        data=transferred,
        dims=["region", "time"],
        coords=dict(
            region=ds_energy.region,
            time=ds_energy.time,
        ),
    ).to_dataset(name=f"{tech}_GWh")
    
    return transferred

    """
    END: commented code below is remainder of template
    --> this function already returns transferred, which means it already returns the aggregated energy, not the weighted discharge.
    --> best rewrite the compute_hydro.py with this part integrated (once HROR is also dealed with)
   
    example input: 
        ds_discharge_raw = xr.open_dataset(r"F:\Masterthesis\SSP370\A\atmospheric_variables\CESM2_discharge.nc")
        ds_discharge = xr.open_dataset("F:\Masterthesis\SSP370\A\atmospheric_variables\bced_CESM2_discharge_2080.nc")
        tech = "inflow"
        nuts_level = 3
    """
df_complete_hdam_filepath = "C:\_ETH\MSc\Masterthesis\data\python\output_HDAM_regression_by_country_clean\JRC_HDAM_complete_with_d2e_70pct_with_NUTS_ID.csv"
df_complete_hdam = pd.read_csv(df_complete_hdam_filepath)
df_compare = df_complete_hdam.copy()
# nuts = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2024_4326.gpkg")
# nuts16 = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2016_4326.gpkg")
# nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
# nuts = gpd.pd.concat([nuts, nutsUK])


ds_discharge_raw = xr.open_dataset(r"F:\Masterthesis\SSP370\A\atmospheric_variables\CESM2_discharge.nc").load()
ds_discharge_test = xr.open_dataset(r"F:\Masterthesis\SSP370\A\atmospheric_variables\bced_CESM2_discharge_2085.nc").load()
#ds_discharge_test_discharge = ds_discharge_test.discharge
# tech = "inflow"
# transferred_test = weighted_aggregation(ds_discharge_test, tech = "inflow", nuts_level=3)
 
cesm_mean_discharge_test = []
cesm_mean_discharge_raw = []
grid_lats = []
grid_lons = []

for _, plant in df_compare.iterrows():
    nearest_lat = ds_discharge_test.lat.sel(
        lat=plant["lat"],
        method="nearest"
    ).values.item()
    nearest_lon = ds_discharge_test.lon.sel(
        lon=plant["lon"],
        method="nearest"
    ).values.item()
    grid_lats.append(nearest_lat)
    grid_lons.append(nearest_lon)

    q = ds_discharge_test.discharge.sel(
        lat=plant["lat"],
        lon=plant["lon"],
        method="nearest"
    )
    q_raw = ds_discharge_raw.discharge.sel(
        lat=plant["lat"],
        lon=plant["lon"],
        method="nearest"
    )
    cesm_mean_discharge_test.append(float(q.mean().values))
    cesm_mean_discharge_raw.append(float(q_raw.mean().values))

# Add to dataframe

df_compare["grid_lat"] = grid_lats
df_compare["grid_lon"] = grid_lons
df_compare["q_mean_CESM_test"] = cesm_mean_discharge_test
df_compare["q_mean_CESM_raw"] = cesm_mean_discharge_raw
# Convert weekly volume [m3/week] -> m3/s
df_compare["q_mean_real_m3s"] = (
    df_compare["q_mean"] / (60 * 60 * 24 * 7)
)

# Ratio
df_compare["ratio_CESM_test_to_real"] = (
    df_compare["q_mean_CESM_test"] /
    df_compare["q_mean_real_m3s"]
)
df_compare["ratio_CESM_raw_to_real"] = (
    df_compare["q_mean_CESM_raw"] /
    df_compare["q_mean_real_m3s"]
)

df_gridbox = (
    df_compare
    .groupby(["grid_lat", "grid_lon"])["q_mean_real_m3s"]
    .sum()
    .reset_index()
    .rename(columns={
        "q_mean_real_m3s": "q_mean_real_gridbox"
    })
)
df_compare = df_compare.merge(
    df_gridbox,
    on=["grid_lat", "grid_lon"],
    how="left"
)
# Ratio
df_compare["ratio_CESM_test_to_real_gridbox"] = (
    df_compare["q_mean_CESM_test"] /
    df_compare["q_mean_real_gridbox"]
)
df_compare["ratio_CESM_raw_to_real_gridbox"] = (
    df_compare["q_mean_CESM_raw"] /
    df_compare["q_mean_real_gridbox"]
)

import matplotlib.pyplot as plt

plt.figure(figsize=(6,6))

plt.scatter(
    df_compare["q_mean_real_gridbox"],
    df_compare["q_mean_CESM_test"],
    alpha=0.5
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Real discharge per gridbox")
plt.ylabel("CESM discharge_test")

plt.grid()
plt.plot(
    [1, 1e6],
    [1, 1e6]
)

plt.show()
plt.figure(figsize=(6,6))

plt.scatter(
    df_compare["q_mean_real_gridbox"],
    df_compare["q_mean_CESM_raw"],
    alpha=0.5
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Real discharge per gridbox")
plt.ylabel("CESM discharge_raw")

plt.grid()
plt.plot(
    [1, 1e6],
    [1, 1e6]
)

plt.show()

    # # Load the JRC dataset
    # file_path = "../inputs/jrc-hydro-power-plant-database.csv"
    # df_jrc = pd.read_csv(file_path)
    # country_code_list = df_jrc["country_code"].unique().tolist()
    # country_name_list = [
    #     country_code_to_country_name(country_code) for country_code in country_code_list
    # ]

    # file_name = f"../inputs/normalized_capacity_{tech}.nc"
    # try:
    #     ds_C = xr.open_dataset(file_name)
    # except FileNotFoundError:
    #     print(
    #         "normalized capacity "
    #         + tech
    #         + " dataset does not exist. Start computing it."
    #     )
    #     # Define the type of power plants to consider
    #     if tech == "ror":
    #         type_code = ["HROR"]
    #     elif tech == "inflow":
    #         type_code = ["HDAM", "HPHS"]

    #     # Create the dataset
    #     ds_C = xr.Dataset(
    #         data_vars=dict(
    #             normalized_capacity=(
    #                 ["lat", "lon", "country"],
    #                 np.zeros((len(lat), len(lon), len(country_name_list))),
    #             ),
    #         ),
    #         coords=dict(country=country_name_list, lat=lat, lon=lon),
    #         attrs=dict(description="Installed hydro capacity (normalized per country)"),
    #     )

    #     # Fill the dataset
    #     for country_code, country_name in zip(country_code_list, country_name_list):
    #         Capacities_JRC = np.zeros((len(lat), len(lon)))
    #         for ii in range(len(lon)):
    #             for jj in range(len(lat)):
    #                 Capacities_JRC[jj, ii] = df_jrc["installed_capacity_MW"][
    #                     (df_jrc["type"].isin(type_code))  # correct technologie
    #                     & (
    #                         df_jrc["country_code"] == country_code
    #                     )  # belongs to correct country
    #                     & (
    #                         lon_edge[ii] < df_jrc["lon"]
    #                     )  # this and next 3 lines: lies within the currently considered grid box
    #                     & (df_jrc["lon"] < lon_edge[ii + 1])
    #                     & (lat_edge[jj] < df_jrc["lat"])
    #                     & (df_jrc["lat"] < lat_edge[jj + 1])
    #                 ].sum()
    #         # Normalize capacities such that sum over each country yields one
    #         ds_C.normalized_capacity.loc[{"country": country_name}] = (
    #             Capacities_JRC[:, :]
    #             / df_jrc["installed_capacity_MW"][
    #                 (df_jrc["type"].isin(type_code))
    #                 & (df_jrc["country_code"] == country_code)
    #             ].sum()
    #         )
    #     ds_C.to_netcdf(file_name)
    #     print("Normalized capacity " + tech + " dataset saved")

    # # Calculate the discharge per country
    # ds_discharge_weighted = []
    # for country in country_name_list:
    #     ds = (
    #         ds_C.normalized_capacity.sel(country=country) * ds_discharge.discharge
    #     ).sum(("lat", "lon"))
    #     ds_discharge_weighted.append(ds)

    # ds_discharge_weighted = xr.concat(ds_discharge_weighted, dim="country")
    # ds_discharge_weighted = ds_discharge_weighted.to_dataset(name="discharge") 

    # return ds_discharge_weighted