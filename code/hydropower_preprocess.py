# -*- coding: utf-8 -*-
"""
Created on Sat May 16 13:37:04 2026

@author: farkg

This Script is the full pipeline of the modelling of hydropower in europe at plantlevel

It consists of several sections:
    Discharge data (ERA5 & CESM2):
        Loading
        Preprocessing
        Biascorrection
    Energy data (entso-e):
        loading
        Preprocessing
    Plant data (JRC Hydro DB):
        Scaling of powercapacity
        Physical model based on complete data
        Estimation of missing data
    Regression
        HROR
        HDAM
    Aggregation
        
It also includes datanalysis and plotting to document the process. 
These can be commented if not needed. To save plots -> SAVE_PLOTS = True
        
"""
import xarray as xr
import geopandas as gpd
import pandas as pd
import salem
import numpy as np
from pathlib import Path
import glob
import matplotlib.pyplot as plt
import os

from ibicus.debias import QuantileMapping
from scipy.spatial import cKDTree
from sklearn.linear_model import TheilSenRegressor
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LogNorm
from scipy.optimize import root_scalar
from scipy.optimize import minimize_scalar
from scipy.optimize import lsq_linear

BASE_OUTPUT_PLOTS = Path("../output/plots")
SAVE_PLOTS = True

# add saving sections: 
    #discharge data/biascorrection
    #reservoir storage cleanup
    #jrc data estimation -> physical model

def get_plot_dir(section_name, enable=True):
    """
    Returns plot directory for a given section.
    Only creates folders if enable=True.
    """
    if not enable:
        return None
    path = BASE_OUTPUT_PLOTS / section_name
    path.mkdir(parents=True, exist_ok=True)
    return path

"""
open discharge data
extract discharge at plant locations
bias correct discharge data
"""
era5_folder = Path("../inputs/ERA5 River discharge/recent")
era_files = sorted(era5_folder.glob("data_version-4.0_consolidated_*.nc"))
era_ds = xr.open_mfdataset(era_files,combine="by_coords",chunks="auto")
era_discharge = era_ds["dis24"]
# shift from last 24h avg -> avg per date
era_discharge["valid_time"] = era_discharge.valid_time - pd.Timedelta(days=1) 
# renameing and align latitude sorting to CESM2 data
era_discharge = (era_discharge.rename({"latitude": "lat", "longitude": "lon", "valid_time": "time"}).sortby("lat"))

hist_start = "1995-01-01"
hist_end   = "2014-12-01"

era5_hist_folder = Path("../inputs/ERA5 River discharge/historical")
era_hist_files = sorted(era5_hist_folder.glob("data_version-4.0_consolidated_*.nc"))
era_hist_ds = xr.open_mfdataset(era_hist_files,combine="by_coords",chunks="auto")
era_hist_discharge = era_hist_ds["dis24"]
# shift from last 24h avg -> avg per date
era_hist_discharge["valid_time"] = era_hist_discharge.valid_time - pd.Timedelta(days=1) 
# renameing and align latitude sorting to CESM2 data
era_hist_discharge = (era_hist_discharge.rename({"latitude": "lat", "longitude": "lon", "valid_time": "time"}).sortby("lat"))
# remove leap days from ERA5 to match CESM data
era_hist_discharge = era_hist_discharge.sel(time=~((era_hist_discharge.time.dt.month == 2) & (era_hist_discharge.time.dt.day == 29)))
# slice to overlapping time
era_hist_discharge = era_hist_discharge.sel(time=slice(hist_start, hist_end))

# F: drive caused problems with large files - get discharge from local folder
SSP370_path = Path(r"F:\Masterthesis\SSP370")
historical_path = Path(r"F:\Masterthesis\historical")

# load cesm data
CESM_hist_A_path = Path("../inputs/CESM2 River discharge/historical/A/atmospheric_variables/CESM2_discharge.nc")
CESM_hist_A_ds = xr.open_dataset(CESM_hist_A_path,chunks="auto")
CESM_hist_A_discharge = CESM_hist_A_ds["discharge"]
# to datetime
CESM_hist_A_discharge["time"] = pd.to_datetime(CESM_hist_A_discharge.indexes["time"].astype(str))
# slice to overlapping time
CESM_hist_A_discharge = CESM_hist_A_discharge.sel(time=slice(hist_start, hist_end))

CESM_hist_B_path = Path("../inputs/CESM2 River discharge/historical/B/atmospheric_variables/CESM2_discharge.nc")
CESM_hist_B_ds = xr.open_dataset(CESM_hist_B_path,chunks="auto")
CESM_hist_B_discharge = CESM_hist_B_ds["discharge"]
# to datetime
CESM_hist_B_discharge["time"] = pd.to_datetime(CESM_hist_B_discharge.indexes["time"].astype(str))
# slice to overlapping time
CESM_hist_B_discharge = CESM_hist_B_discharge.sel(time=slice(hist_start, hist_end))

CESM_hist_C_path = Path("../inputs/CESM2 River discharge/historical/C/atmospheric_variables/CESM2_discharge.nc")
CESM_hist_C_ds = xr.open_dataset(CESM_hist_C_path,chunks="auto")
CESM_hist_C_discharge = CESM_hist_C_ds["discharge"]
# to datetime
CESM_hist_C_discharge["time"] = pd.to_datetime(CESM_hist_C_discharge.indexes["time"].astype(str))
# slice to overlapping time
CESM_hist_C_discharge = CESM_hist_C_discharge.sel(time=slice(hist_start, hist_end))

CESM_A_path = Path("../inputs/CESM2 River discharge/SSP370/A/atmospheric_variables/CESM2_discharge.nc")
CESM_A_ds = xr.open_dataset(CESM_A_path,chunks="auto")
CESM_A_discharge = CESM_A_ds["discharge"]
# to datetime
CESM_A_discharge["time"] = pd.to_datetime(CESM_A_discharge.indexes["time"].astype(str))

CESM_B_path = Path("../inputs/CESM2 River discharge/SSP370/B/atmospheric_variables/CESM2_discharge.nc")
CESM_B_ds = xr.open_dataset(CESM_B_path,chunks="auto")
CESM_B_discharge = CESM_B_ds["discharge"]
# to datetime
CESM_B_discharge["time"] = pd.to_datetime(CESM_B_discharge.indexes["time"].astype(str))

CESM_C_path = Path("../inputs/CESM2 River discharge/SSP370/C/atmospheric_variables/CESM2_discharge.nc")
CESM_C_ds = xr.open_dataset(CESM_C_path,chunks="auto")
CESM_C_discharge = CESM_C_ds["discharge"]
# to datetime
CESM_C_discharge["time"] = pd.to_datetime(CESM_C_discharge.indexes["time"].astype(str))

# print(era_discharge)
# print(era_hist_discharge)
# print(CESM_hist_A_discharge)
# print(CESM_hist_B_discharge)
# print(CESM_hist_C_discharge)
# print(CESM_A_discharge)
# print(CESM_B_discharge)
# print(CESM_C_discharge)

JRC_DB = pd.read_csv("../inputs/jrc-hydro-power-plant-database.csv")
plant_lat = xr.DataArray(JRC_DB["lat"].values, dims="plant")
plant_lon = xr.DataArray(JRC_DB["lon"].values, dims="plant")
plant_id = xr.DataArray(JRC_DB["id"].values, dims="plant")

def extract_plants(da,plant_lat,plant_lon,plant_id,max_valid_nan_fraction=1.0,max_distance_deg=None):
    """
    Extract plant time series using nearest valid grid cell.
    Parameters
    max_valid_nan_fraction : float
        Fraction of NaNs allowed in a grid cell (over time).
        1.0 = only cells that are fully NaN are excluded.
        0.0 = strict (no NaNs allowed at all)
    max_distance_deg : float or None
        Maximum allowed distance for nearest grid cell match.
        e.g. 1.0 for ~100 km cutoff, None = no cutoff
    Returns
    DataArray (time × plant)
    """
    # 1. Identify valid grid cells based on time series behavior
    nan_frac = da.isnull().mean("time")
    valid_mask = nan_frac < max_valid_nan_fraction
    # if everything is invalid, fail early
    if not valid_mask.any():
        raise ValueError("No valid grid cells found. Check input data.")
    da_valid = da.where(valid_mask)
    # 2. Build KDTree on valid grid (lat-lon space)
    mean_field = da_valid.mean("time")
    stacked = mean_field.stack(points=("lat", "lon")).dropna("points")
    coords = np.column_stack([stacked["lat"].values, stacked["lon"].values])
    tree = cKDTree(coords)
    plant_coords = np.column_stack([plant_lat.values, plant_lon.values])
    dist, idx = tree.query(plant_coords)
    # check if within max_distance
    if max_distance_deg is not None:
        bad = dist > max_distance_deg
        rel_dist = dist/max_distance_deg
        #print(f"maximal distance relative to tolerance: {rel_dist.max()}")
        if np.any(bad):
            print(f"Warning: {bad.sum()} plants exceed max distance threshold")
    # select nearest valid grid points
    selected_points = stacked.isel(points=idx)
    # 3. Extract full time series from selected grid cells
    da_selected = da.sel(
        lat=xr.DataArray(selected_points["lat"].values, dims="plant"),
        lon=xr.DataArray(selected_points["lon"].values, dims="plant"),
        method="nearest"
    )
    #Handle remaining NaNs in time dimension NaN -> 0
    da_selected = da_selected.fillna(0)
    # add plant_id
    da_selected = da_selected.assign_coords(plant_id=("plant", plant_id.values))
    return da_selected

max_valid_nan_fraction=1.0 # 1.0-> only exclude completly invalid coords
max_distance_deg=0.5 # ~100km per deg, to ignore this -> None
CESM_hist_A_plants = extract_plants(CESM_hist_A_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
CESM_hist_B_plants = extract_plants(CESM_hist_B_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
CESM_hist_C_plants = extract_plants(CESM_hist_C_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
CESM_A_plants = extract_plants(CESM_A_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
CESM_B_plants = extract_plants(CESM_B_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
CESM_C_plants = extract_plants(CESM_C_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg)
ERA_hist_plants = extract_plants(era_hist_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg/10)
ERA_full_plants = extract_plants(era_discharge,plant_lat,plant_lon,plant_id,max_valid_nan_fraction,max_distance_deg/10)

# Quantile mapping requires the FULL time series
# for each plant -> time must be a single chunk
# Parallelization should happen over plants
chunk_dict = {
    "plant": 100,
    "time": -1,
}
CESM_hist_A_plants = CESM_hist_A_plants.chunk(chunk_dict)
CESM_hist_B_plants = CESM_hist_B_plants.chunk(chunk_dict)
CESM_hist_C_plants = CESM_hist_C_plants.chunk(chunk_dict)

CESM_A_plants = CESM_A_plants.chunk(chunk_dict)
CESM_B_plants = CESM_B_plants.chunk(chunk_dict)
CESM_C_plants = CESM_C_plants.chunk(chunk_dict)

ERA_hist_plants = ERA_hist_plants.chunk(chunk_dict)
ERA_full_plants = ERA_full_plants.chunk(chunk_dict)
# make ERA_full_plants data easily callable as ts = ERA_full_plants.sel(plant_id=id)
ERA_full_plants = ERA_full_plants.swap_dims({"plant": "plant_id"})

# for the HDAM regression the ERA_full_plants data is needed in absolute volunme data per week (starting Monday)
ERA_daily_m3 = ERA_full_plants * 86400
ERA_weekly_m3 = (ERA_daily_m3.resample(time="W-SUN").sum())
ERA_weekly_m3["time"] = (ERA_weekly_m3.time - pd.Timedelta(days=6))

# # check if discharge is detected at locations -> nearest is good enough
# def zero_fraction(da):
#     """
#     Returns fraction of timesteps where discharge == 0
#     for each plant
#     """
#     # ensure time chunking only (important for stability)
#     da = da.chunk({"time": -1})
#     return (da == 0).mean(dim="time")

# zero_cesm_A = zero_fraction(CESM_hist_A_plants).compute()
# zero_cesm_B = zero_fraction(CESM_hist_B_plants).compute()
# zero_cesm_C = zero_fraction(CESM_hist_C_plants).compute()
# zero_era_hist = zero_fraction(ERA_hist_plants).compute()
# zero_era_full = zero_fraction(ERA_full_plants).compute()
# zero_df = pd.DataFrame({
#     "CESM_A": zero_cesm_A,
#     "CESM_B": zero_cesm_B,
#     "CESM_C": zero_cesm_C,
#     "ERA_hist": zero_era_hist,
#     "ERA_full": zero_era_full,
# })
# zero_df["plant_id"] = np.arange(len(zero_df))
# # reorder columns
# zero_df = zero_df[["plant_id", "CESM_A", "CESM_B", "CESM_C", "ERA_hist", "ERA_full"]]
# print(zero_df.describe())

# def nan_fraction(da):
#     """
#     Returns fraction of timesteps where discharge == nan
#     for each plant
#     (for nan-analysis to work adjust extract_plants function, to not dropna, not filter nan and not fillna)
#     """
#     # ensure time chunking only (important for stability)
#     da = da.chunk({"time": -1})
#     return da.isnull().mean(dim="time")

# nan_cesm_A = nan_fraction(CESM_hist_A_plants).compute()
# nan_cesm_B = nan_fraction(CESM_hist_B_plants).compute()
# nan_cesm_C = nan_fraction(CESM_hist_C_plants).compute()
# nan_era_hist = nan_fraction(ERA_hist_plants).compute()
# nan_era_full = nan_fraction(ERA_full_plants).compute()
# nan_df = pd.DataFrame({
#     "CESM_A": nan_cesm_A,
#     "CESM_B": nan_cesm_B,
#     "CESM_C": nan_cesm_C,
#     "ERA_hist": nan_era_hist,
#     "ERA_full": nan_era_full,
# })
# nan_df["plant_id"] = np.arange(len(nan_df))
# # reorder columns
# nan_df = nan_df[["plant_id", "CESM_A", "CESM_B", "CESM_C", "ERA_hist", "ERA_full"]]
# print(nan_df.describe())

# bad_plants = nan_df[
#     (nan_df["CESM_A"] == 1) |
#     (nan_df["ERA_hist"] == 1)
# ]
# print(len(bad_plants))
# print(bad_plants.head())
# # 7 plants in ERA5 data (2828,3713,3943,4021,4034,4073,4140) and two plants in CESM2 data (3695,3719)

# idx_bad = bad_plants["plant_id"].values
# bg = CESM_hist_A_discharge.mean(dim="time")#era_hist_discharge.mean(dim="time")#
# q95 = np.nanquantile(bg.values, 0.95)
# plt.figure(figsize=(10, 6))
# plt.pcolormesh(
#     bg["lon"],
#     bg["lat"],
#     bg,
#     cmap="viridis",
#     vmin=0,
#     vmax=q95,
#     shading="auto"
# )
# plt.scatter(
#     plant_lon.values[idx_bad],
#     plant_lat.values[idx_bad],
#     color="red",
#     s=5,
#     label="Bad plants"
# )
# plt.colorbar(label="Mean discharge")
# plt.legend()
# plt.title("discharge grid + bad plants")
# plt.show()

# # plotting seasonal changes of valid cesm data
# month_groups = {
#     "Jan-Feb": [1, 2],
#     "Mar-Apr": [3, 4],
#     "May-Jun": [5, 6],
#     "Jul-Aug": [7, 8],
#     "Sep-Oct": [9, 10],
#     "Nov-Dec": [11, 12],
# }
# fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
# axes = axes.flatten()
# for ax, (label, months) in zip(axes, month_groups.items()):
#     da_sel = CESM_hist_A_discharge.sel(time=CESM_hist_A_discharge.time.dt.month.isin(months))
#     nan_fraction = da_sel.isnull().mean("time")
#     pcm = ax.pcolormesh(nan_fraction["lon"],nan_fraction["lat"],nan_fraction,cmap="viridis",vmin=0,vmax=1,shading="auto")
#     ax.set_title(label)
#     ax.set_xlabel("Longitude")
#     ax.set_ylabel("Latitude")
# cbar = fig.colorbar(pcm,ax=axes,shrink=0.9,label="Fraction of NaNs")
# plt.suptitle("Seasonal fraction of NaNs in CESM discharge")
# plt.show()


def compute_metrics(obs, sim):
    """
    Compute validation metrics.
    Parameters
    obs : np.ndarray
        Reference observations (ERA5)
    sim : np.ndarray
        Simulated or corrected data (CESM)
    Returns
    dict
    Metrics
    RMSE
        Root Mean Square Error.
        Lower is better.
        Penalizes large deviations strongly.
    Bias
        Mean signed difference.
        Positive -> overestimation.
        Negative -> underestimation.
        Ideal value = 0.
    Correlation
        Pearson correlation coefficient.
        Measures temporal agreement.
        1 = perfect match.
    NSE
        Nash-Sutcliffe Efficiency.
        NSE = 1:
            perfect agreement
        NSE = 0:
            model performs like climatological mean
        NSE < 0:
            model worse than using mean flow
    """
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs = obs[mask]
    sim = sim[mask]
    rmse = np.sqrt(np.mean((sim - obs) ** 2))
    bias = np.mean(sim - obs)
    corr = np.corrcoef(obs, sim)[0, 1]
    nse = 1 - (np.sum((sim - obs) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
    return {
        "RMSE": rmse,
        "Bias": bias,
        "Correlation": corr,
        "NSE": nse,
    }


def qm_single_location(obs, hist, target):
    """
    Quantile mapping for one plant.
    Parameters
    obs :
        ERA5 historical reference
    hist :
        CESM historical
    target :
        CESM data to correct
        (historical or future)
    Returns
    corrected target series
    """
    qm = QuantileMapping()
    # fit_mask = np.isfinite(obs) & np.isfinite(hist)
    # corrected = qm.apply(obs[fit_mask][:, None, None],hist[fit_mask][:, None, None],target[:, None, None])
    corrected = qm.apply(obs[:, None, None],hist[:, None, None],target[:, None, None])
    corrected = corrected[:, 0, 0]
    corrected = np.clip(corrected, 0, None)
    return corrected

def bias_correct_xarray_old(reference_da,historical_da,target_da):
    """
    Plant-wise quantile mapping using ibicus.
    Parameters
    reference_da :
        ERA5 historical discharge
    historical_da :
        CESM historical discharge
    target_da :
        CESM data to correct
        (historical or future)
    Returns
    corrected xarray DataArray
    """
    corrected = xr.apply_ufunc(qm_single_location,
        reference_da,historical_da,target_da,
        input_core_dims=[["time"],["time"],["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        join="override",
    )
    corrected = corrected.assign_coords(target_da.coords)
    return corrected

def bias_correct_xarray(reference_da, historical_da, target_da):
    """
    Plant-wise quantile mapping using ibicus.
    Parameters
    reference_da :
        ERA5 historical discharge
    historical_da :
        CESM historical discharge
    target_da :
        CESM data to correct
        (historical or future)
    Returns
    corrected xarray DataArray
    """
    # Align chunks across all inputs: match the chunking scheme of target_da to prevent chunk fragmentation
    if target_da.chunks is not None:
        # Match chunks for non-core dimensions ('plant')
        plant_chunks = target_da.chunks[target_da.get_axis_num("plant")][0]
        reference_da = reference_da.chunk({"plant": plant_chunks})
        historical_da = historical_da.chunk({"plant": plant_chunks})
        # Match chunks for core dimensions ('time'): If time is chunked, ibicus needs the whole time series at once
        reference_da = reference_da.chunk({"time": -1})
        historical_da = historical_da.chunk({"time": -1})
        target_da = target_da.chunk({"time": -1})
    # Run the processing step
    corrected = xr.apply_ufunc(
        qm_single_location,
        reference_da, historical_da, target_da,
        input_core_dims=[["time"], ["time"], ["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        join="override", 
    )
    # Drop broken inherited coords, then copy cleanly
    corrected = corrected.drop_vars(
        [c for c in corrected.coords if c != "time"], 
        errors="ignore"
    )
    # Force assign all coordinates and index structures directly from target_da
    corrected = corrected.assign_coords(target_da.coords)
    return corrected

def bias_correct_xarray_ibicus(reference_da,historical_da,target_da):
    """
    Plant-wise quantile mapping using ibicus.
    Parameters
    reference_da :
        ERA5 historical discharge
    historical_da :
        CESM historical discharge
    target_da :
        CESM data to correct
        (historical or future)
    Returns
    corrected xarray DataArray
    """
    corrected = xr.apply_ufunc(qm_single_location,
        reference_da,historical_da,target_da,
        input_core_dims=[["time"],["time"],["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        join="override",
    )
    corrected["time"] = target_da["time"]
    return corrected


def validate_bias_correction(obs_da,raw_da,corrected_da,plants=[23, 45, 67]):
    """
    Validation plots and metrics.
    """
    # GLOBAL METRICS
    metrics_raw = compute_metrics(
        obs_da.values.flatten(),
        raw_da.values.flatten(),
    )
    metrics_corrected = compute_metrics(
        obs_da.values.flatten(),
        corrected_da.values.flatten(),
    )
    metrics_df = pd.DataFrame({
        "Raw CESM": metrics_raw,
        "Bias Corrected": metrics_corrected,
    })
    print("\n================ GLOBAL METRICS ================\n")
    print(metrics_df)
    # PLOTS
    for plant in plants:
        obs = obs_da.isel(plant=plant).compute()
        raw = raw_da.isel(plant=plant).compute()
        bc = corrected_da.isel(plant=plant).compute()
        # TIME SERIES
        plt.figure(figsize=(14, 4))
        plt.plot(obs.time,obs,label="ERA5")
        plt.plot(raw.time,raw,label="CESM raw",alpha=0.7)
        plt.plot(bc.time,bc,label="CESM corrected",alpha=0.7)
        plt.title(f"Plant {plant} — Time Series")
        plt.ylabel("Discharge")
        plt.legend()
        plt.grid()
        plt.show()
        # QQ PLOT LINEAR
        q = np.linspace(0, 1, 500)
        obs_q = np.quantile(obs, q)
        raw_q = np.quantile(raw, q)
        bc_q = np.quantile(bc, q)
        plt.figure(figsize=(6, 6))
        plt.plot(obs_q,raw_q,label="Raw CESM")
        plt.plot(obs_q,bc_q,label="Bias corrected")
        plt.plot(obs_q,obs_q,"k--",label="Perfect fit")
        plt.xlabel("ERA5 quantiles")
        plt.ylabel("CESM quantiles")
        plt.title(f"Plant {plant} — QQ Plot (linear)")
        plt.legend()
        plt.grid()
        plt.show()
        # QQ PLOT LOG
        plt.figure(figsize=(6, 6))
        plt.plot(obs_q,raw_q,label="Raw CESM")
        plt.plot(obs_q,bc_q,label="Bias corrected")
        plt.plot(obs_q,obs_q,"k--",label="Perfect fit")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("ERA5 quantiles")
        plt.ylabel("CESM quantiles")
        plt.title(f"Plant {plant} — QQ Plot (log)")
        plt.legend()
        plt.grid()
        plt.show()


# bias correction trained on historical overlap
# and applied to historical CESM itself
# for validation purposes
CESM_hist_A_bc = bias_correct_xarray(
    reference_da=ERA_hist_plants,
    historical_da=CESM_hist_A_plants,
    target_da=CESM_hist_A_plants,
)
# # validation
# validate_bias_correction(
#     obs_da=ERA_hist_plants,
#     raw_da=CESM_hist_A_plants,
#     corrected_da=CESM_hist_A_bc,
#     plants=[23, 45, 67],
# )

# generate/load bias corrected future CESM data
if not os.path.exists("../inputs/CESM2 River discharge/SSP370 bc/CESM_A_bc.nc"):
    CESM_A_bc = bias_correct_xarray(
    reference_da=ERA_hist_plants,
    historical_da=CESM_hist_A_plants,
    target_da=CESM_A_plants,
    )
    CESM_A_bc.to_netcdf("../inputs/CESM2 River discharge/SSP370 bc/CESM_A_bc.nc")
else:
    CESM_A_bc = xr.open_dataarray("../inputs/CESM2 River discharge/SSP370 bc/CESM_A_bc.nc")

if not os.path.exists("../inputs/CESM2 River discharge/SSP370 bc/CESM_B_bc.nc"):
    CESM_B_bc = bias_correct_xarray(
    reference_da=ERA_hist_plants,
    historical_da=CESM_hist_B_plants,
    target_da=CESM_B_plants,
    )
    CESM_B_bc.to_netcdf("../inputs/CESM2 River discharge/SSP370 bc/CESM_B_bc.nc")
else:
    CESM_B_bc = xr.open_dataarray("../inputs/CESM2 River discharge/SSP370 bc/CESM_B_bc.nc")

if not os.path.exists("../inputs/CESM2 River discharge/SSP370 bc/CESM_C_bc.nc"):
    CESM_C_bc = bias_correct_xarray(
    reference_da=ERA_hist_plants,
    historical_da=CESM_hist_C_plants,
    target_da=CESM_C_plants,
    )
    CESM_C_bc.to_netcdf("../inputs/CESM2 River discharge/SSP370 bc/CESM_C_bc.nc")
else:
    CESM_C_bc = xr.open_dataarray("../inputs/CESM2 River discharge/SSP370 bc/CESM_C_bc.nc")

# check mean discharge alignment
era_mean = ERA_full_plants.mean(dim="time").compute()
cesm_mean = CESM_A_bc.mean(dim="time").compute()
plt.figure(figsize=(7, 7))
plt.loglog(era_mean,cesm_mean,".",alpha=0.5,)
vmin = min(era_mean.min().item(), cesm_mean.min().item())
vmax = max(era_mean.max().item(), cesm_mean.max().item())
plt.loglog([vmin, vmax],[vmin, vmax],"--")
plt.xlabel("ERA5 mean discharge (2016-2025)")
plt.ylabel("CESM2 bias-corrected mean discharge (A: 2080-2099)")
plt.title("Plant-wise Mean Discharge Comparison")
plt.grid(True, which="both")
plt.tight_layout()
plt.show()
# check discharge developement
cesm_hist_mean = CESM_hist_A_bc.mean(dim="time").compute()
cesm_mean = CESM_A_bc.mean(dim="time").compute()
plt.figure(figsize=(7, 7))
plt.loglog(cesm_hist_mean,cesm_mean,".",alpha=0.5,)
vmin = min(cesm_hist_mean.min().item(), cesm_mean.min().item())
vmax = max(cesm_hist_mean.max().item(), cesm_mean.max().item())
plt.loglog([vmin, vmax],[vmin, vmax],"--")
plt.xlabel("CESM2 bias-corrected mean discharge (A: 1995-2014)")
plt.ylabel("CESM2 bias-corrected mean discharge (A: 2080-2099)")
plt.title("Plant-wise Mean Discharge Comparison")
plt.grid(True, which="both")
plt.tight_layout()
plt.show()

CESM_A_bc = CESM_A_bc.swap_dims({"plant": "plant_id"})
CESM_B_bc = CESM_B_bc.swap_dims({"plant": "plant_id"})
CESM_C_bc = CESM_C_bc.swap_dims({"plant": "plant_id"})
# make CESM_bc data easily callable as ts = CESM_bc.sel(plant_id=id)

"""
open entso-e data
prepare for regression
"""

def preprocess_entsoe_generation(filepath,power_col="Generation (MW)",mtu_col="MTU (CET/CEST)",small_gap_threshold_h=168,):
    """
    Preprocess raw ENTSO-E generation data while preserving the original
    interval structure. Raw as in: as created with the enstoe_API_hydro_db.py script.
    
    ENTSO-E generation data is NOT guaranteed to contain regular hourly intervals.
    The MTU intervals may contain:
        - DST artefacts
        - duplicated timestamps
        - zero-length intervals
        - apparent 2h intervals during DST shifts
        - true data gaps
        - malformed intervals
    Therefore we can NOT blindly interpret timestamps.
    Instead:
        1. Parse intervals explicitly
        2. Compute raw durations
        3. Correct known DST artefacts
        4. Detect true gaps
        5. Flag invalid intervals
        6. Convert average power -> interval energy

    The returned dataframe still contains the ORIGINAL intervals,
    but now with physically interpretable durations and energy values.

    We interpret Generation (MW) as average power over the interval.
    Therefore: energy_MWh = power_MW * duration_h

    PARAMETERS:
    filepath : str or Path
        Path to raw ENTSO-E csv file.
    power_col : str
        Column containing generation power values.
    mtu_col : str
        Column containing ENTSO-E interval strings.
    small_gap_threshold_h : float
        Maximum gap size still considered recoverable.
        Example: 168 h = 1 week

    RETURNS:
    df : pandas.DataFrame
        Original interval rows plus:
        start               parsed interval start
        end                 parsed interval end
        duration_h_raw      raw duration from timestamps
        duration_h          corrected physical duration
        valid_interval      whether interval is considered usable
        interval_class      classification of interval type
        gap_h               estimated missing duration
        energy_MWh          interval energy
    """
    # load raw data
    filepath = Path(filepath)
    df = pd.read_csv(filepath)

    # SPLIT MTU INTERVAL STRING
    # ENTSO-E stores intervals as: "01.01.2019 00:00 - 01.01.2019 01:00"
    mtu_split = df[mtu_col].str.split(" - ", expand=True)
    df["start"] = pd.to_datetime(mtu_split[0],dayfirst=True,errors="coerce")
    df["end"] = pd.to_datetime(mtu_split[1],dayfirst=True,errors="coerce")

    # RAW INTERVAL DURATION
    # Compute the apparent duration directly from timestamps.
    # This duration is NOT yet trustworthy because ENTSO-E timestamps
    # contain DST artefacts.
    df["duration_h_raw"] = (df["end"] - df["start"]).dt.total_seconds() / 3600.0
    # initialize corrected duration
    df["duration_h"] = df["duration_h_raw"]
    # initialize classification
    df["interval_class"] = "valid_normal"
    # initialize validity
    df["valid_interval"] = True
    # initialize gap estimate
    df["gap_h"] = 0.0

    # DST CORRECTION LOGIC
    # ENTSO-E timestamps are given in CET/CEST and therefore contain
    # apparent duration anomalies during DST transitions.
    # SPRING FORWARD:
    #   apparent duration +1h
    # FALL BACK:
    #   apparent duration -1h

    # real time durations are between 0.25h up to 1h so if 1 hour was added the interval would be at most 2h and at least over 1h
    mask_dst_forward = ((df["duration_h_raw"] > 1) & (df["duration_h_raw"] <= 2))
    # if that is the case subtracting 1 hour should fix the duration
    df.loc[mask_dst_forward, "duration_h"] = (df.loc[mask_dst_forward, "duration_h_raw"] - 1)
    df.loc[mask_dst_forward, "interval_class"] = "dst_forward"
    # real time durations are between 0.25h up to 1h so if 1 hour was subtracted the interval would still be above -1h and at most 0h
    mask_dst_backward = ((df["duration_h_raw"] > -1)  & (df["duration_h_raw"] <= 0))
    # if that is the case adding 1 hour should fix the duration
    df.loc[mask_dst_backward, "duration_h"] = (df.loc[mask_dst_backward, "duration_h_raw"] + 1)
    df.loc[mask_dst_backward, "interval_class"] = "dst_backward"

    # DETECT TRUE GAPS / INVALID INTERVALS
    # After DST correction:
    #   duration_h > 2
    # strongly suggests missing data or malformed intervals.
    # Likewise:
    #   duration_h <= -1
    # indicates impossible interval ordering.
    # These are initially marked invalid.
    mask_invalid_gap = df["duration_h"] > 2
    mask_invalid_negative = df["duration_h"] <= -1
    df.loc[mask_invalid_gap, "valid_interval"] = False
    df.loc[mask_invalid_negative, "valid_interval"] = False
    df.loc[mask_invalid_gap, "interval_class"] = "gap_or_missing"
    df.loc[mask_invalid_negative, "interval_class"] = "invalid_negative"

    # SMALL GAP HANDLING
    # If a gap is relatively small, we:
    #   - assume previous interval represents the intended resolution
    #   - restore the expected duration
    #   - keep interval usable
    # BUT we still preserve information about the missing duration.
    # Large gaps remain invalid.
    for i in range(len(df)):
        if not df.loc[i, "valid_interval"]:
            # fallback expected duration: use previous valid interval duration if available
            if i > 0:
                expected_duration = df.loc[i - 1, "duration_h"]
            else:
                expected_duration = 1.0
            raw_duration = df.loc[i, "duration_h_raw"]
            gap_h = raw_duration - expected_duration
            df.loc[i, "gap_h"] = gap_h
            # small gap: keep interval but use expected duration
            if gap_h < small_gap_threshold_h:
                df.loc[i, "duration_h"] = expected_duration
                df.loc[i, "valid_interval"] = True
                df.loc[i, "interval_class"] = "small_gap_corrected"
            # large gap: preserve invalid status
            else:
                df.loc[i, "interval_class"] = "large_gap"

    # COMPUTE INTERVAL ENERGY
    # ENTSO-E generation values are interpreted as:
    #   average power over interval
    # therefore: energy = power * duration
    # Using corrected physical duration.
    df["energy_MWh"] = (df[power_col] * df["duration_h"])

    # FINAL SORTING
    df = df.sort_values("start").reset_index(drop=True)
    return df

# aliases are needed for entso-e data
aliases = {"UK": "GB","EL": "GR"}

# define HDAM_countries - previously AT,BG,CH,ES,FR,IT,NO,PT,RO,SE for reservoir
HDAM_countries = ['AT', 'BG', 'CH', 'EL', 'ES', 'FR', 'HR', 'IT', 'ME', 'NO', 'PT', 'RO', 'RS', 'SE']

hdam_max_power_entsoe = {}
weekly_dict = {}
invalid_weeks_dict = {}
eff = 0.9 # reservoir generation efficiency

for c_jrc in HDAM_countries:
    print(f"\nProcessing {c_jrc}...")
    c = aliases.get(c_jrc, c_jrc)
    # load generation data
    hdam_generation_path = f"../inputs/enstoe/generation_HDAM_2016-2025/{c}_generation_HDAM_2016-2025.csv"
    hdam_generation = preprocess_entsoe_generation(hdam_generation_path)
    # get maximal power generated in entso-e data
    hdam_max_power_entsoe[c_jrc] = (hdam_generation["valid_interval"]*hdam_generation["Generation (MW)"]).max()
    # group into weeks
    hdam_generation["week_start"] = (hdam_generation["start"] - pd.to_timedelta(hdam_generation["start"].dt.weekday, unit="D")).dt.normalize()
    invalid_intervals = hdam_generation.loc[~hdam_generation["valid_interval"]]
    invalid_weeks = set()
    for _, row in invalid_intervals.iterrows():
            current = row["week_start"]
            end = row["end"]
            while current <= end:
                week = current
                invalid_weeks.add(week)
                current += pd.Timedelta(days=7)
    weekly = (hdam_generation.groupby("week_start").agg(generation_energy_MWh=("energy_MWh", "sum")).reset_index())
    weekly["valid_week"] = (~weekly["week_start"].isin(invalid_weeks))
    # load storage data
    hdam_storage = pd.read_csv(f"../inputs/enstoe/storage_raw_2016-2025/{c}_storage_raw_2016-2025.csv")
    mtu_split = hdam_storage["MTU (CET/CEST)"].str.split(" - ", expand=True)
    hdam_storage["week_start"] = pd.to_datetime(mtu_split[0],dayfirst=True).dt.normalize()
    hdam_storage["storage"] = (hdam_storage["Storage (MWh)"].replace(0, np.nan))
    hdam_storage = hdam_storage[["week_start", "storage"]].sort_values("week_start")
    weekly = weekly.merge(hdam_storage,on="week_start",how="left")
    weekly = weekly.sort_values("week_start")
    weekly["storage"] = (weekly["storage"].interpolate(method="linear"))
    weekly["storage_original"] = weekly["storage"].copy()
    # compute storage delta as level this week minus level previous week -> measures rise positively and drop negatively
    weekly["storage_prev"] = weekly["storage"].shift(1)
    weekly["storage_delta"] = (weekly["storage"] - weekly["storage_prev"])
    # estimate maximal possible outflow by generation (hdam+hphs) -> no natural inflow, no pumped
    # get HPHS data if available
    total_outflow = weekly.copy()
    hphs_generation_path = f"../inputs/enstoe/generation_HPHS_2016-2025/{c}_generation_HPHS_2016-2025.csv"
    if Path(hphs_generation_path).exists():  
        hphs_generation = preprocess_entsoe_generation(hphs_generation_path)
        # group into weeks
        hphs_generation["week_start"] = (hphs_generation["start"] - pd.to_timedelta(hphs_generation["start"].dt.weekday, unit="D")).dt.normalize()
        invalid_intervals_hphs = hphs_generation.loc[~hphs_generation["valid_interval"]]
        invalid_weeks_hphs = invalid_weeks.copy()
        for _, row in invalid_intervals_hphs.iterrows():
                current = row["week_start"]
                end = row["end"]
                while current <= end:
                    week = current
                    invalid_weeks_hphs.add(week)
                    current += pd.Timedelta(days=7)
        weekly_hphs = (hphs_generation.groupby("week_start").agg(hphs_generation_energy_MWh=("energy_MWh", "sum")).reset_index())
        weekly_hphs["hphs_valid_week"] = (~weekly_hphs["week_start"].isin(invalid_weeks_hphs))
        weekly_hphs = weekly_hphs[["week_start", "hphs_valid_week", "hphs_generation_energy_MWh"]].sort_values("week_start")
        total_outflow = total_outflow.merge(weekly_hphs,on="week_start",how="left")
        total_outflow = total_outflow.sort_values("week_start")
        total_outflow["hphs_generation_energy_MWh"] = total_outflow["hphs_generation_energy_MWh"].where(total_outflow["hphs_valid_week"]==True, 0)
        total_outflow["combined_generation_energy_MWh"] = total_outflow["generation_energy_MWh"] + total_outflow["hphs_generation_energy_MWh"]
    else:
        total_outflow["combined_generation_energy_MWh"] = total_outflow["generation_energy_MWh"]
        #print("no hphs data")
        
    # if storage_delta drops more than generation could cause outflow -> bad data -> interpolate
    total_outflow["outflow"] = total_outflow["combined_generation_energy_MWh"]/eff
    total_outflow["spill"] = total_outflow["outflow"] + total_outflow["storage_delta"]
    #total_outflow.loc[total_outflow["spill"]<0, "storage"] = np.nan
    bad_storage_data = (total_outflow["spill"]<0)
    total_outflow.loc[bad_storage_data, "storage"] = np.nan
    total_outflow["storage"] = (total_outflow["storage"].interpolate(method="linear"))
    # recompute deltas
    total_outflow["storage_prev"] = total_outflow["storage"].shift(1)
    total_outflow["storage_delta"] = (total_outflow["storage"] - total_outflow["storage_prev"])
    hdam_data = total_outflow.copy()
    # compute energy inflow
    hdam_data["energy_inflow_MWh"] = (hdam_data["storage_delta"] + hdam_data["generation_energy_MWh"] / eff)
    # if energy inflow is NaN (mostly edges)
    hdam_data.loc[hdam_data["energy_inflow_MWh"].isna(),"valid_week"] = False
    # if energy inflow is negative
    hdam_data.loc[hdam_data["energy_inflow_MWh"] < 0,"valid_week"] = False
    # there is a shift in datareporting from 2024 to 2025 yielding an error in week_start: 2024-12-30
    if c_jrc=="CH":
        hdam_data.loc[hdam_data["week_start"]=="2024-12-30","valid_week"] = False
    invalid_weeks_dict[c_jrc] = (hdam_data.loc[~hdam_data["valid_week"]])
    hdam_data = (hdam_data.loc[hdam_data["valid_week"]])
    weekly_dict[c_jrc] = hdam_data
    # plot storage data processing save plots in new section reservoir storage
    plt.figure(figsize=(12, 5))
    plt.plot(hdam_data["week_start"], hdam_data["storage_original"],label="Original", linewidth=2)
    plt.plot(hdam_data["week_start"], hdam_data["storage"],label="Corrected", linewidth=1.25)
    # highlight corrected points
    plt.scatter(
        hdam_data.loc[bad_storage_data, "week_start"],
        hdam_data.loc[bad_storage_data, "storage"],
        color="red",
        linewidths=2,
        alpha=0.7, 
        label="Corrected points",
        zorder=3
    )
    plt.title(f"{c_jrc} Storage Correction")
    plt.xlabel("Week")
    plt.ylabel("Storage (MWh)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

manual_exclusions = {
        "HU": ["2024-07-02", "2024-07-03"],
        "RS": ["2017-07-27", "2017-08-14", "2018-02-24", "2019-06-01", "2020-11-09", "2024-07-25", "2024-07-26", "2024-07-27", "2024-07-28"],
        "CH": ["2025-05-01", "2025-06-30", "2025-07-01"],
        "CZ": ["2019-04-02", "2019-04-03", "2020-04-28", "2021-06-05", "2024-12-31", "2025-01-01", "2025-01-02"],
    }    
manual_selection = {
    "AT": ["2016", "2025"],
    "BA": ["2022", "2025"],
    "BE": ["2016", "2025"],
    "BG": ["2016", "2025"],
    "CH": ["2025", "2025"],
    "CZ": ["2019", "2025"],
    "DE": ["2016", "2025"],
    "ES": ["2016", "2025"],
    "FI": ["2016", "2025"],
    "FR": ["2016", "2025"],
    "GB": ["2016", "2025"],
    "HR": ["2016", "2025"],
    "HU": ["2016", "2025"],
    "IE": ["2016", "2025"],
    "IT": ["2016", "2025"],
    "LT": ["2016", "2025"],
    "LV": ["2016", "2025"],
    "MK": None,
    "NO": ["2022", "2025"],
    "PL": ["2016", "2023"],
    "PT": ["2016", "2025"],
    "RO": ["2016", "2025"],
    "RS": ["2016", "2025"],
    "SI": ["2016", "2025"],
    "SK": ["2016", "2025"],
    "XK": None
}
# define HROR_countries - previously AT,CH,ES,IT,FR,DE for RoR
HROR_countries = ['AT', 'BE', 'BG', 'CH', 'CZ', 'DE', 'ES', 'FI', 'FR', 'HR', 'HU', 'IE', 'IT', 'LV', 'PL', 'PT', 'RO', 'RS', 'SI', 'SK', 'UK']
hror_max_power_entsoe = {}
daily_dict = {}
for c_jrc in HROR_countries:#['RS']:#
    print(f"\nProcessing {c_jrc}...")
    c = aliases.get(c_jrc, c_jrc)
    # load generation data
    hror_generation_path = f"../inputs/enstoe/generation_HROR_2016-2025/{c}_generation_HROR_2016-2025.csv"
    hror_generation = preprocess_entsoe_generation(hror_generation_path)
    # invalidate bad data and aggregate to daily
    hror_generation["date"] = (hror_generation["start"].dt.floor("D"))
    if c_jrc in manual_exclusions:
       exclude_dates = pd.to_datetime(manual_exclusions[c_jrc])
    else:
       exclude_dates = []
    hror_generation.loc[hror_generation["Generation (MW)"] == 0,"Generation (MW)"] = np.nan
    hror_generation["valid_generation"] = (hror_generation["valid_interval"] & hror_generation["Generation (MW)"].notna() & (hror_generation["date"].isin(exclude_dates)==False))
    hror_generation["valid_duration_h"] = np.where(hror_generation["valid_generation"],hror_generation["duration_h"],0.0)
    hror_generation["valid_energy_MWh"] = np.where(hror_generation["valid_generation"],hror_generation["energy_MWh"],0.0)
    HROR_data = (hror_generation.groupby("date").agg(valid_duration_h=("valid_duration_h","sum"),valid_energy_MWh=("valid_energy_MWh","sum")).reset_index())
    HROR_data["daily_avg_MW"] = (HROR_data["valid_energy_MWh"] / HROR_data["valid_duration_h"])
    # accept days with 23-25h of data
    HROR_data["valid_day"] = ((HROR_data["valid_duration_h"] >= 23) & (HROR_data["valid_duration_h"] <= 25))
    HROR_data = (HROR_data.loc[HROR_data["valid_day"]])
    # get maximal power generated in entso-e data
    hror_max_power_entsoe[c_jrc] = (hror_generation["valid_generation"]*hror_generation["Generation (MW)"]).max()
    # filter with manual selection
    selection = manual_selection.get(c, None)
    if selection is None:
        print(f"{c_jrc}: skipped (no valid data)")
        continue
    start_year, end_year = selection
    HROR_data = HROR_data[(HROR_data["date"].dt.year >= int(start_year)) & (HROR_data["date"].dt.year <= int(end_year))]
    daily_dict[c_jrc] = HROR_data
# plot for data analysis comment if not needed    
for country, df in daily_dict.items():
    df = df.copy()
    plt.figure(figsize=(14, 4))
    plt.plot(df["date"],df["daily_avg_MW"],linewidth=0.8)
    plt.title( f"{country} HROR generation"f"\n{df['date'].min().date()} → {df['date'].max().date()}")
    plt.xlabel("Date")
    plt.ylabel("Average daily power generation [MW]")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
     
HPHS_countries = ['AT', 'BA', 'BE', 'BG', 'CH', 'CZ', 'DE', 'EL', 'ES', 'FR', 'HR', 'IE', 'IT', 'LT', 'NO', 'PL', 'PT', 'RS', 'SI', 'SK', 'UK']
hphs_max_power_entsoe = {}
for c_jrc in HPHS_countries:
    print(f"\nProcessing {c_jrc}...")
    c = aliases.get(c_jrc, c_jrc)
    # load generation data
    hphs_generation_path = f"../inputs/enstoe/generation_HPHS_2016-2025/{c}_generation_HPHS_2016-2025.csv"
    hphs_generation = preprocess_entsoe_generation(hphs_generation_path)
    # get maximal power generated in entso-e data
    hphs_max_power_entsoe[c_jrc] = (hphs_generation["valid_interval"]*hphs_generation["Generation (MW)"]).max()

"""
The following section completes the JRC hydro DB where data is missing with estimates.
The data will be used and for the modelling of the hydropower at plantlevel and is therefore required.
"""
# create scaled powercapacity in JRC DB
JRC_DB["scaled_capacity_MW"] = JRC_DB["installed_capacity_MW"]
# max power comparison from JRC and entso-e
HDAM_power_capacity = {}
JRC_HDAM = JRC_DB[JRC_DB["type"] == "HDAM"]
installed_capacity_hdam = (JRC_HDAM.groupby("country_code")["installed_capacity_MW"].sum())
for c in hdam_max_power_entsoe.keys():
    entsoe_max = hdam_max_power_entsoe[c]
    jrc_max = installed_capacity_hdam[c]
    scaling_factor = max(entsoe_max / jrc_max, 1.0)
    HDAM_power_capacity[c] = [entsoe_max, jrc_max, scaling_factor]
    mask = ((JRC_DB["country_code"] == c) & (JRC_DB["type"] == "HDAM"))
    JRC_DB.loc[mask, "scaled_capacity_MW"] *= scaling_factor
HROR_power_capacity = {}
JRC_HROR = JRC_DB[JRC_DB["type"] == "HROR"]
installed_capacity_hror = (JRC_HROR.groupby("country_code")["installed_capacity_MW"].sum())
for c in hror_max_power_entsoe.keys():
    entsoe_max = hror_max_power_entsoe[c]
    jrc_max = installed_capacity_hror[c]
    scaling_factor = max(entsoe_max / jrc_max, 1.0)
    HROR_power_capacity[c] = [entsoe_max, jrc_max, scaling_factor]
    mask = ((JRC_DB["country_code"] == c) & (JRC_DB["type"] == "HROR"))
    JRC_DB.loc[mask, "scaled_capacity_MW"] *= scaling_factor
HPHS_power_capacity = {}
JRC_HPHS = JRC_DB[JRC_DB["type"] == "HPHS"]
installed_capacity_hphs = (JRC_HPHS.groupby("country_code")["installed_capacity_MW"].sum())
for c in hphs_max_power_entsoe.keys():
    entsoe_max = hphs_max_power_entsoe[c]
    jrc_max = installed_capacity_hphs[c]
    scaling_factor = max(entsoe_max / jrc_max, 1.0)
    HPHS_power_capacity[c] = [entsoe_max, jrc_max, scaling_factor]
    mask = ((JRC_DB["country_code"] == c) & (JRC_DB["type"] == "HPHS"))
    JRC_DB.loc[mask, "scaled_capacity_MW"] *= scaling_factor
    
# JRC hydro data supplementation
P_str = "installed_capacity_MW"
H_str = "dam_height_m"
E_str = "storage_capacity_MWh"
V_str = "volume_Mm3"
# drop zeros in dam height, storage cap and volume and turn nan
cols = [H_str, E_str, V_str]
for col in cols:
    JRC_DB[col] = JRC_DB[col].replace(0, np.nan)
    
# get head information with dam_height_m for every plant -> keep only relevant part
df = JRC_DB.copy()
data_cols = [P_str, H_str, V_str, E_str]
df = df[df["type"].isin(["HDAM", "HPHS"])]
df = df[["id"] + data_cols]
# remeber which data was estimated
df_est = df.copy()
df_est[data_cols] = (df_est[data_cols].isna())

"""
lets assume E = const * V * H
where the const includes rho*g*correction factor
where the correction factor is required to scale a dam height down to the actual Head.

since errors are multiplicative we use log-space to get additive errors
-> log(const) = log(E/V) - log(H) = log(E/(V*H))
-> to find const we use: log(const) = median(log(const)) = median(log(E/(V*H)))
the median is better than the mean as it is more robust against outliers

with:
    rho = 1000
    g = 9.81
    units time [h] -> [s] = 1/3600
    dam_height to Head -> should be slightly below 1
                
-> with alpha = 2.3792016331814856
    dam_height to Head would be = 0.87310151676384789
    -> this is phisically very plausible
    
"""

# mask of plants which have data available in all three cols
mask = df[cols].notna().all(axis=1)
H = df.loc[mask, H_str]
V = df.loc[mask, V_str]
E = df.loc[mask, E_str]
P = df.loc[mask, P_str]

log_alpha = np.log(E / (V * H))
alpha = np.exp(np.median(log_alpha))
# add save section for jrc data estimation to save this plot and maybe more from further down
dam2Head = alpha/(1000*9.81/3600)
print("Estimated alpha:", alpha)
print("-> dam2Head estimate:", dam2Head)
E_pred = alpha * V * H
# Plot accuracy or E prediction
plt.figure(figsize=(7, 7))
plt.loglog(E_pred,E,".",alpha=0.5,ms=10,zorder=3)
vmin = min(E.min().item(), E_pred.min().item())
vmax = max(E.max().item(), E_pred.max().item())
plt.loglog([vmin, vmax],[vmin, vmax],"--",zorder=2)
plt.xlabel("Real")
plt.ylabel("Predicted")
plt.title("Plant-wise Energy Storage Capacity")
plt.grid(True, which="both",zorder=1)
plt.tight_layout()
plt.show()


# # 3D data visualization
# mask_0 = (
#     np.isfinite(H) & (H > 0) &
#     np.isfinite(V) & (V > 0) &
#     np.isfinite(E) & (E > 0) &
#     np.isfinite(P) & (P > 0)
# )
# H_plot = np.log10(H[mask_0])
# V_plot = np.log10(V[mask_0])
# E_plot = np.log10(E[mask_0])
# P_plot = P[mask_0]
# # box limits
# x_min, x_max = H_plot.min(), H_plot.max()
# y_min, y_max = V_plot.min(), V_plot.max()
# z_min, z_max = E_plot.min(), E_plot.max()
# # physical model plane
# Hx, Vy = np.meshgrid(np.linspace(x_min, x_max, 400),np.linspace(y_min, y_max, 400))
# Ez = Hx + Vy + np.log10(alpha)
# Ez = np.where((Ez >= z_min) & (Ez <= z_max), Ez, np.nan)
# front_mask = E_plot >= H_plot + V_plot + np.log10(alpha)
# back_mask  = E_plot < H_plot + V_plot + np.log10(alpha)

# fig = plt.figure(figsize=(10, 8))
# ax = fig.add_subplot(111, projection='3d')
# # shadows
# ax.scatter(H_plot, V_plot, z_min, s=10, alpha=0.2, color='black')
# ax.scatter(H_plot, y_max, E_plot, s=10, alpha=0.2, color='black')
# ax.scatter(x_min, V_plot, E_plot, s=10, alpha=0.2, color='black')
# sc_b = ax.scatter(
#     H_plot[back_mask], V_plot[back_mask], E_plot[back_mask],
#     c=P_plot[back_mask],
#     cmap="viridis",
#     norm=LogNorm(),
#     s=10,
#     alpha=0.6,
#     zorder=10
# )
# ax.plot_wireframe(
#     Hx, Vy, Ez,
#     color="gray",
#     linewidth=0.5,
#     alpha=0.6,
#     zorder=20
# )
# sc_f = ax.scatter(
#     H_plot[front_mask], V_plot[front_mask], E_plot[front_mask],
#     c=P_plot[front_mask],
#     cmap="viridis",
#     norm=LogNorm(),
#     s=10,
#     alpha=1,
#     zorder = 100
# )
# ax.set_xlabel("log10(H)")
# ax.set_ylabel("log10(V)")
# ax.set_zlabel("log10(E)")
# cbar = plt.colorbar(sc_b)
# cbar.set_label("P")
# plt.show()

# where just one value is missing, this model can be applied directly
#define missing masks where just one stat is missing
H_missing = df[H_str].isna() & df[E_str].notna() & df[V_str].notna()
E_missing = df[E_str].isna() & df[H_str].notna() & df[V_str].notna()
V_missing = df[V_str].isna() & df[H_str].notna() & df[E_str].notna()
# fill H = E/(alpha*V)
df.loc[H_missing, H_str] = (df.loc[H_missing, E_str] / (alpha * df.loc[H_missing, V_str]))
# fill E = alpha*V*H
df.loc[E_missing, E_str] = (alpha * df.loc[E_missing, V_str] * df.loc[E_missing, H_str])
# fill V = E/(alpha*H)
df.loc[V_missing, V_str] = (df.loc[V_missing, E_str] / (alpha * df.loc[V_missing, H_str]))
# remeber which data was estimated
df_est_1 = df.copy()
df_est_1[data_cols] = (df_est_1[data_cols].isna())
df_est_2 = df_est_1.copy()
df_est_2[cols] = df_est_2[cols].where(df_est_2[cols].sum(axis=1) != 2,  False)
# there are also rows where 2 or all data is missing. We need an additional model based on Powercapacity
def plot_relationships(df, x_col, y_col):
    data = df[[x_col, y_col]].dropna()
    x = data[x_col]
    y = data[y_col]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    # lin-lin
    axes[0,0].scatter(x, y, s=5)
    axes[0,0].set_title("lin-lin")
    # log-lin
    axes[0,1].scatter(x, y, s=5)
    axes[0,1].set_xscale("log")
    axes[0,1].set_title("log-lin")
    # lin-log
    axes[1,0].scatter(x, y, s=5)
    axes[1,0].set_yscale("log")
    axes[1,0].set_title("lin-log")
    # log-log
    axes[1,1].scatter(x, y, s=5)
    axes[1,1].set_xscale("log")
    axes[1,1].set_yscale("log")
    axes[1,1].set_title("log-log")
    for ax in axes.flatten():
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
    plt.tight_layout()
    plt.show()
    
power_model = df.copy()
# remove unphysical zeros
# in IT some plants have Powercapacity = 0 and should be ignored
for c in data_cols:
    power_model.loc[power_model[c] <= 0, c] = np.nan
# for data analysis comment if not needed      
# plot relationships of power capacity and the other data
plot_relationships(power_model, P_str, H_str)
plot_relationships(power_model, P_str, V_str)
plot_relationships(power_model, P_str, E_str)
"""
plots reveal good correlation of power capacity to storage capacity in the log-log plot
the correlation of power capacity to volume is recognisable in the log-log plot but much less clear and much more scattered in a cloud
the dam_height is also cloudy but it does have structure just not in a correlated fashion so it seems the least correlated

-> all plots suggest that a simple linear fit in log-log space is resonable
-> so our models will be log(y)=log(a)+b*log(P) <--> y=a*P^b

this will not be an accurate predictor, but a reasonable starting point and an error-metric, 
from which and with which we can then adjust to find physically meaningfull estimates

-> get a linear fit through the log-log space which is robust to outliers
-> about half of the data overestimated and about half underestimated
-> we want a median slope and a median intercept
-> the regression solver we want is called Theil-Sen Regressor
"""
def TS_fit_power_model(df, x_col, y_col):
    """
    Robust log-log regression using Theil-Sen estimator.
    Returns:
        a (intercept in log space)
        b (slope)
        model
    """
    data = df[[x_col, y_col]].dropna()
    logx = np.log(data[x_col].values).reshape(-1, 1)
    logy = np.log(data[y_col].values)
    model = TheilSenRegressor().fit(logx, logy)
    a = model.intercept_
    b = model.coef_[0]
    return a, b, model

def plot_model_fit(df, x_col, y_col, a, b):
    data = df[[x_col, y_col]].dropna()
    x = data[x_col]
    y = data[y_col]
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = np.exp(a) * x_line**b
    plt.figure()
    plt.scatter(x, y, s=5, label="data")
    plt.plot(x_line, y_line, color="red", label="fit")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.legend()
    plt.show()
    
# fit TS-model to data
a_H, b_H, model_H = TS_fit_power_model(power_model, P_str, H_str)
a_V, b_V, model_V = TS_fit_power_model(power_model, P_str, V_str)
a_E, b_E, model_E = TS_fit_power_model(power_model, P_str, E_str)
# plot fits 
plot_model_fit(power_model, P_str, H_str, a_H, b_H)
plot_model_fit(power_model, P_str, V_str, a_V, b_V)
plot_model_fit(power_model, P_str, E_str, a_E, b_E)

def compute_residuals_full(df, x_col, y_col, a, b):
    """
    Compute residuals in absolute and relative form.
    Returns a DataFrame with:
    - x (power)
    - y (true value)
    - y_pred
    - rel_residual (y / y_pred)
    """
    data = df[[x_col, y_col]].dropna()
    x = data[x_col].values
    y = data[y_col].values
    y_pred = np.exp(a) * x**b
    rel_res = y / y_pred
    data_out = pd.DataFrame({
        "power": x,
        "y": y,
        "y_pred": y_pred,
        "rel_residual": rel_res
    })
    return data_out

def plot_rel_residuals(res_df, name):
    plt.figure()
    plt.scatter(res_df["power"], res_df["rel_residual"], s=5)
    plt.xscale("log")
    plt.yscale("log")
    plt.axhline(1, linestyle="--", color="red")
    plt.xlabel("power")
    plt.ylabel("relative residual (y / y_pred)")
    plt.title(f"Relative residuals of {name} vs power capacity")
    plt.show()
    
# compute residuals
res_H = compute_residuals_full(power_model, P_str, H_str, a_H, b_H)
res_V = compute_residuals_full(power_model, P_str, V_str, a_V, b_V)
res_E = compute_residuals_full(power_model, P_str, E_str, a_E, b_E)
# plot residuals vs Power capacity 
plot_rel_residuals(res_H, H_str)
plot_rel_residuals(res_V, V_str)
plot_rel_residuals(res_E, E_str)

"""
now we use the found models to fill the gaps in the dataset

with the power-based models we get an initial expression
with the distribution of the rediduals we can define relative errors based on power capacity and error quantile
with the error of the estimated values on the physical model 
we know how much we have to adjust the estimation with a fraction of relative errors: e/(v*h)
such that the physical model holds.
the relative errors are determined such that each is within the same smallest quantile of the error-distribution
that way we use the only data we have with the power capacity, yet also guide the solution if any additional data is available to obtain physical meaningfull data predictions
"""
# identify rows that still contain gaps
df_nan = df[df[[H_str, E_str, V_str]].isna().any(axis=1)].copy()

def get_local_residuals(res_df, P, n_neighbors=200):
    res_df = res_df.copy()
    res_df["dist"] = np.abs(np.log(res_df["power"]) - np.log(P))
    res_df = res_df.sort_values("dist")
    return res_df.iloc[:n_neighbors]

def filter_residuals(res_df, need_increase):
    if need_increase:
        return res_df[res_df["rel_residual"] > 1]
    else:
        return res_df[res_df["rel_residual"] < 1]
    
def solve_row(row, alpha, res_E, res_V, res_H, model_E, model_V, model_H, n_neighbors=200, return_stats = False):
    P = row[P_str]
    H = row[H_str]
    V = row[V_str]
    E = row[E_str]
    H_missing = pd.isna(H)
    V_missing = pd.isna(V)
    E_missing = pd.isna(E)
    # predictions 
    def predict(model, P):
        return np.exp(model.intercept_) * P**model.coef_[0]
    H_pred = predict(model_H, P)
    V_pred = predict(model_V, P)
    E_pred = predict(model_E, P)
    H0 = H if not H_missing else H_pred
    V0 = V if not V_missing else V_pred
    E0 = E if not E_missing else E_pred
    # compute mismatch wrt physical model
    x = E0 / (V0 * H0) - alpha
    target_fraction = 1 - x / (E0 / (V0 * H0))
    # determine direction
    if x > 0:
        # need ↓E, ↑V,H
        dir_E = False
        dir_V = True
        dir_H = True
    else:
        # need ↑E, ↓V,H
        dir_E = True
        dir_V = False
        dir_H = False
    # get residual sets to adjust predictions towards matching the physical model
    def prepare(res_df, direction, missing):
        if not missing:
            return np.ones(n_neighbors+1)  # if data is available it will not be changed (relative adjustments = 1)
        local = filter_residuals(res_df, direction) # only rel_res which adjust prediction in the right direction
        local = get_local_residuals(local, P, n_neighbors)
        vals = local["rel_residual"].values
        # direction-aware sorting
        if direction:  # need increase (values > 1)
            vals = np.sort(vals)  # ascending: 1 → large
        else:  # need decrease (values < 1)
            vals = np.sort(vals)[::-1]  # descending: 1 → small
        return np.insert(vals, 0, 1.0)
    rE = prepare(res_E, dir_E, E_missing)
    rV = prepare(res_V, dir_V, V_missing)
    rH = prepare(res_H, dir_H, H_missing)
    # align lengths
    n = min(len(rE), len(rV), len(rH))
    rE = rE[:n]
    rV = rV[:n]
    rH = rH[:n]
    # fraction series
    frac = rE / (rV * rH)
    q_vals = np.linspace(0, 1, len(frac))
    # find solution
    if x < 0: # ascending
        idx = np.searchsorted(frac, target_fraction)
    else: # descending → sign flip
        idx = np.searchsorted(-frac, -target_fraction)
    # set interpolation indexes
    if idx == 0:
        i0, i1 = 0, 1
    elif idx >= len(frac):
        i0, i1 = len(frac)-2, len(frac)-1
    else:
        i0, i1 = idx-1, idx
    # get interpolation values
    f0, f1 = frac[i0], frac[i1]
    # interpolation weight
    if f1 != f0:
        w = (target_fraction - f0) / (f1 - f0)
    else:
        w = 0
    # interpolate the rest
    def interp(arr):
        return arr[i0] + w * (arr[i1] - arr[i0])
    q = interp(q_vals)
    rE_q = interp(rE)
    rV_q = interp(rV)
    rH_q = interp(rH)
    # corrected values
    E_new = E0 * rE_q if E_missing else E
    V_new = V0 * rV_q if V_missing else V
    H_new = H0 * rH_q if H_missing else H
    out = {
        "id": row["id"],
        "storage_capacity_MWh": E_new,
        "volume_Mm3": V_new,
        "dam_height_m": H_new,
        "q": q
    }    
    if return_stats:
        stats = {
        "P": P,
        "H_pred": H_pred,
        "V_pred": V_pred,
        "E_pred": E_pred,
        "H_new": H_new,
        "V_new": V_new,
        "E_new": E_new,
        "rE": rE,
        "rV": rV,
        "rH": rH,
        "frac": frac,
        "q_vals": q_vals,
        "target_fraction": target_fraction,
        "q": q,
        "rE_q": rE_q,
        "rH_q": rH_q,
        "rV_q": rV_q,
        "dir_E": dir_E,
        "dir_V": dir_V,
        "dir_H": dir_H,
    }
        return out, stats
    else:
        return out

results = []
for i, row in df_nan.iterrows():
    out = solve_row(row, alpha, res_E, res_V, res_H, model_E, model_V, model_H, n_neighbors=100)
    results.append(out)
results_df = pd.DataFrame(results)
results_df = results_df.set_index("id")
df_complete = df.copy()
df_complete = df_complete.set_index("id")
df_complete.loc[results_df.index, cols] = (results_df[cols])
# d2e estimates
d2e_estimate = df_complete["dam_height_m"]*alpha/1000000 #use dam_height instead of E/V ratio → divide by 1M to get right units MWh/Mm3 → MWh/m3
df_complete["d2e_estimate"] = d2e_estimate
df_complete = df_complete.reset_index()

cols_complete = cols + ["d2e_estimate"]
JRC_DB_complete = JRC_DB.copy()
JRC_DB_complete = JRC_DB_complete.set_index("id")
JRC_DB_complete.loc[df_complete["id"], cols_complete] = (df_complete.set_index("id")[cols_complete])
JRC_DB_complete = JRC_DB_complete.reset_index()

# keep track of which data was estimated and how
df_estimated = df_est.copy()
df_estimated[data_cols] = df_est[data_cols].astype(int)+df_est_1[data_cols].astype(int)+df_est_2[data_cols].astype(int)
df_estimated["q"] = (df_estimated["id"].map(results_df["q"]))

"""
plotting results and visualizations not saved automatically
"""
# some plots to visualize results
plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.hist(df["storage_capacity_MWh"].dropna(), bins=100, alpha=0.5, label="given")
plt.hist(df_complete["storage_capacity_MWh"], bins=100, alpha=0.5, label="filled")
plt.title("E distribution")
plt.legend()
plt.subplot(1,3,2)
plt.hist(df["volume_Mm3"].dropna(), bins=100, alpha=0.5, label="given")
plt.hist(df_complete["volume_Mm3"], bins=100, alpha=0.5, label="filled")
plt.title("V distribution")
plt.legend()
plt.subplot(1,3,3)
plt.hist(df["dam_height_m"].dropna(), bins=100, alpha=0.5, label="given")
plt.hist(df_complete["dam_height_m"], bins=100, alpha=0.5, label="filled")
plt.title("H distribution")
plt.legend()
plt.tight_layout()
plt.show()

# test prediction model
df_reference = df_complete.loc[df_complete.index[mask]]
test_df = df_reference.copy()
test_df[P_str] = test_df[P_str].replace(0, np.nan)
test_df = test_df.dropna(subset=data_cols)
test_df[E_str] = np.nan
test_df[V_str] = np.nan
test_df[H_str] = np.nan
results_test = []
for i, row in test_df.iterrows():
    out = solve_row(row, alpha, res_E, res_V, res_H, model_E, model_V, model_H)
    results_test.append(out)
results_test = pd.DataFrame(results_test, index=test_df.index)

# visualize test data: predicted vs real
plt.scatter(df_reference.loc[test_df.index, E_str],results_test[E_str])
plt.xscale("log")
plt.yscale("log")
plt.xlabel("True E")
plt.ylabel("Predicted E")
plt.plot([1e3,3e5],[1e3,3e5],'k--')
plt.show()
plt.scatter(df_reference.loc[test_df.index, V_str],results_test[V_str])
plt.xscale("log")
plt.yscale("log")
plt.xlabel("True V")
plt.ylabel("Predicted V")
plt.plot([3e0,1e3],[3e0,1e3],'k--')
plt.show()
plt.scatter(df_reference.loc[test_df.index, H_str],results_test[H_str])
plt.xscale("log")
plt.yscale("log")
plt.xlabel("True H")
plt.ylabel("Predicted H")
plt.plot([1e2,3e2],[1e2,3e2],'k--')
plt.show()

def plot_residual_funnel(res_df, P_target, need_increase, n_neighbors=200):
    # full dataset
    full = res_df.copy()
    # directional filter
    if need_increase:
        directional = full[full["rel_residual"] > 1]
    else:
        directional = full[full["rel_residual"] < 1]
    # nearest neighbors in log(P)
    directional = directional.copy()
    directional["dist"] = np.abs(np.log(directional["power"]) - np.log(P_target))
    local = directional.sort_values("dist").iloc[:n_neighbors]
    # plotting
    plt.figure(figsize=(10, 6))
    # full residual cloud
    plt.scatter(full["power"], full["rel_residual"],s=5, alpha=0.15, label="all residuals")
    # directional filter
    plt.scatter(directional["power"], directional["rel_residual"],s=10, alpha=0.4, label="directional filter")
    # local neighborhood
    plt.scatter(local["power"], local["rel_residual"],s=15, alpha=0.9, label="local P-neighborhood")
    # highlight final selected ordering
    #local_sorted = local.sort_values("rel_residual")
    #plt.plot(local_sorted["power"], local_sorted["rel_residual"],color="black", linewidth=1, alpha=0.8, label="final ordered set")
    plt.xscale("log")
    plt.yscale("log")
    plt.axhline(1, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Power capacity P (log)")
    plt.ylabel("Relative residual (log)")
    plt.title("Residual Selection Funnel")
    plt.legend()
    plt.tight_layout()
    plt.show()
    
up = True
Powerpoint = 20
NN = 100
plot_residual_funnel(res_E,Powerpoint,up,NN)
plot_residual_funnel(res_H,Powerpoint,(up!=1),NN)
plot_residual_funnel(res_V,Powerpoint,(up!=1),NN)

def plot_residual_quantile_process(res_E,res_V,res_H,P_target,direction,n_neighbors=100):
    dir_E = direction
    dir_H = (direction==False)
    dir_V = (direction==False)
    fig, axes = plt.subplots(2, 3,figsize=(16, 9))
    configs = [
        ("E", res_E, dir_E),
        ("V", res_V, dir_V),
        ("H", res_H, dir_H),
    ]
    selected_sets = {}
    for j, (name, res_df, need_increase) in enumerate(configs):
        full = res_df.copy()
        directional = filter_residuals(full, need_increase)
        directional = directional.copy()
        local = get_local_residuals(directional, P_target, n_neighbors)
        vals = local["rel_residual"].values
        if need_increase:
            vals = np.sort(vals)
        else:
            vals = np.sort(vals)[::-1]
        vals = np.insert(vals, 0, 1.0)
        q = np.linspace(0, 1, len(vals))
        selected_sets[name] = (q, vals)
        # TOP ROW
        ax = axes[0, j]
        ax.scatter(full["power"],full["rel_residual"],s=5,alpha=0.15,color="gray",label="all residuals")
        ax.scatter(directional["power"],directional["rel_residual"],s=8,alpha=0.25,color="orange",label="direction-compatible")
        ax.scatter(local["power"],local["rel_residual"],s=10,alpha=0.9,label="selected neighbors")
        ax.axvline(P_target,color="black",linestyle="--",alpha=0.5,linewidth=1)
        ax.axhline(1,color="red",linestyle="--",linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{name} residual selection")
        ax.set_xlabel("Power capacity P")
        ax.set_ylabel("relative residual")
        # BOTTOM ROW
        ax2 = axes[1, j]
        ax2.plot(q,vals,linewidth=2)
        ax2.scatter(q,vals,s=15)
        ax2.axhline(1,color="red",linestyle="--",linewidth=1)
        ax2.set_yscale("log")
        ax2.set_title(f"{name} quantile curve")
        ax2.set_xlabel("quantile")
        ax2.set_ylabel("residual factor")
    plt.tight_layout()
    plt.show()
    return selected_sets

def plot_quantile_coupling(P_target,alpha,res_E,res_V,res_H,model_E,model_V,model_H,n_neighbors=100):
    row_demo = pd.Series({
        "id": -1,
        P_str: P_target,
        H_str: np.nan,
        V_str: np.nan,
        E_str: np.nan
    })
    result, stats = solve_row(row_demo,alpha,res_E,res_V,res_H,model_E,model_V,model_H,n_neighbors=n_neighbors,return_stats=True)
    q = stats["q_vals"]
    rE = stats["rE"]
    rV = stats["rV"]
    rH = stats["rH"]
    rE_q = stats["rE_q"]
    rH_q = stats["rH_q"]
    rV_q = stats["rV_q"]
    frac = stats["frac"]
    q_target = stats["q"]
    target_fraction = stats["target_fraction"]
    # plotting
    fig = plt.figure(figsize=(6, 10))
    gs = fig.add_gridspec(4, 1,
        height_ratios=[2.5, 1, 1, 1],
        hspace=0.15)
    # TOP PANEL : FRACTION CURVE
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(q,frac,linewidth=3,label=r"$r_E / (r_V r_H)$")
    ax0.scatter(q,frac,s=25)
    ax0.axhline(target_fraction,color="red",linestyle="--",linewidth=1.5,label="target fraction")
    ax0.axvline(q_target,color="black",linestyle="--",linewidth=1.5,label=f"solution quantile q={q_target:.3f}")
    #ax0.scatter(q_target,target_fraction,alpha=0.4,s=25,zorder=10)
    ax0.set_ylabel("fraction")
    ax0.set_yscale("log")
    ax0.set_title(f"Physical consistency matching at P = {P_target:.2f} MW")
    ax0.legend()
    # LOWER PANELS : RESIDUAL CURVES
    configs = [
        ("E residual factor", rE, rE_q),
        ("V residual factor", rV, rV_q),
        ("H residual factor", rH, rH_q),
    ]
    for i, (label, vals, rq) in enumerate(configs):
        ax = fig.add_subplot(gs[i+1], sharex=ax0)
        ax.plot(q,vals,linewidth=2)
        ax.scatter(q,vals,s=20)
        ax.axvline(q_target,color="black",linestyle="--",linewidth=1)
        val_q = np.interp(q_target, q, vals)
        #ax.scatter(q_target,val_q,s=20,zorder=10)
        ax.axhline(rq,color="red",linestyle="--",linewidth=1)
        ax.set_ylabel(label)
        ax.set_yscale("log")
    ax.set_xlabel("shared quantile")
    plt.show()
    return result, stats
P_target=40
result, stats = plot_quantile_coupling(P_target=P_target,alpha=alpha,res_E=res_E,res_V=res_V,res_H=res_H,model_E=model_E,model_V=model_V,model_H=model_H,n_neighbors=100)
selected = plot_residual_quantile_process(res_E,res_V,res_H,P_target=P_target,direction = stats["dir_E"],n_neighbors=100)

def plot_model_mapping_3d(alpha,res_E,res_V,res_H,model_E,model_V,model_H,P_min,P_max,n_points=60,n_neighbors=40,show_real_data=True):
    # logarithmic power samples
    P_vals = np.logspace(np.log10(P_min),np.log10(P_max),n_points)
    pred_points = []
    corr_points = []
    q_vals = []
    for P_now in P_vals:
        row_demo = pd.Series({
            "id": -1,
            P_str: P_now,
            H_str: np.nan,
            V_str: np.nan,
            E_str: np.nan
        })
        result, stats = solve_row(row_demo,alpha,res_E,res_V,res_H,model_E,model_V,model_H,n_neighbors=n_neighbors,return_stats=True)
        pred_points.append([
            np.log10(stats["H_pred"]),
            np.log10(stats["V_pred"]),
            np.log10(stats["E_pred"])
        ])
        corr_points.append([
            np.log10(stats["H_new"]),
            np.log10(stats["V_new"]),
            np.log10(stats["E_new"])
        ])
        q_vals.append(stats["q"])
    pred_points = np.array(pred_points)
    corr_points = np.array(corr_points)
    q_vals = np.array(q_vals)
    # plot setup
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    # optionally show real data
    if show_real_data:
        mask_real = (
            np.isfinite(H) & (H > 0) &
            np.isfinite(V) & (V > 0) &
            np.isfinite(E) & (E > 0) &
            np.isfinite(P) & (P > 0)
        )
        ax.scatter(
            np.log10(H[mask_real]),
            np.log10(V[mask_real]),
            np.log10(E[mask_real]),
            c="gray",
            s=10,
            alpha=0.3
        )
        mask_0 = (
            np.isfinite(H) & (H > 0) &
            np.isfinite(V) & (V > 0) &
            np.isfinite(E) & (E > 0) &
            np.isfinite(P) & (P > 0))
        H_plot = np.log10(H[mask_0])
        V_plot = np.log10(V[mask_0])
        E_plot = np.log10(E[mask_0])
        P_plot = P[mask_0]
        # box limits
        x_min, x_max = H_plot.min(), H_plot.max()
        y_min, y_max = V_plot.min(), V_plot.max()
        z_min, z_max = E_plot.min(), E_plot.max()
    else: 
        # determine bounds
        all_x = np.concatenate([pred_points[:,0], corr_points[:,0]])
        all_y = np.concatenate([pred_points[:,1], corr_points[:,1]])
        all_z = np.concatenate([pred_points[:,2], corr_points[:,2]])
        x_min, x_max = all_x.min(), all_x.max()
        y_min, y_max = all_y.min(), all_y.max()
        z_min, z_max = all_z.min(), all_z.max()
    Hx, Vy = np.meshgrid(np.linspace(x_min, x_max, 400),np.linspace(y_min, y_max, 400))
    Hx, Vy = np.meshgrid(np.linspace(x_min, x_max, 100),np.linspace(y_min, y_max, 100))
    Ez = Hx + Vy + np.log10(alpha)
    Ez = np.where((Ez >= z_min) & (Ez <= z_max),Ez,np.nan)
    ax.plot_wireframe(Hx,Vy,Ez,color="gray",linewidth=0.5,alpha=0.4)
    # prediction trajectory
    ax.plot(
        pred_points[:,0],
        pred_points[:,1],
        pred_points[:,2],
        color="grey",#"darkorange",
        linewidth=2,
        alpha=0.9,
        label="power-law prediction trajectory"
    )
    cmap = plt.cm.viridis
    norm = LogNorm(vmin=P_vals.min(), vmax=P_vals.max())
    sc1 = ax.scatter(
        pred_points[:,0],
        pred_points[:,1],
        pred_points[:,2],
        c=P_vals,
        cmap=cmap,
        norm=norm,
        s=10
    )
    # corrected trajectory
    ax.plot(
        corr_points[:,0],
        corr_points[:,1],
        corr_points[:,2],
        color="grey",#"blue",
        linewidth=2,
        alpha=1,
        label="physically corrected trajectory"
    )
    sc2 = ax.scatter(
        corr_points[:,0],
        corr_points[:,1],
        corr_points[:,2],
        c=P_vals,
        cmap=cmap,
        norm=norm,
        s=10
    )
    # mapping vectors
    for i in range(len(P_vals)):
        ax.plot(
            [pred_points[i,0], corr_points[i,0]],
            [pred_points[i,1], corr_points[i,1]],
            [pred_points[i,2], corr_points[i,2]],
            color="black",
            linewidth=1,
            alpha=0.35
        )
    # labels
    ax.set_xlabel("log10(H)")
    ax.set_ylabel("log10(V)")
    ax.set_zlabel("log10(E)")
    ax.set_title(
        "Projection of power-law predictions onto physical manifold"
    )
    ax.legend()
    cbar = plt.colorbar(sc1)
    cbar.set_label("P")
    plt.show()
    
P_valid = P[P > 0]
plot_model_mapping_3d(alpha,res_E,res_V,res_H,model_E,model_V,model_H,
    P_min=P_valid.min(),
    P_max=P_valid.max(),
    n_points=100,
    n_neighbors=100,
    show_real_data=True
)

def plot_projection_to_plane(alpha):
    mask_0 = (
        np.isfinite(H) & (H > 0) &
        np.isfinite(V) & (V > 0) &
        np.isfinite(E) & (E > 0) &
        np.isfinite(P) & (P > 0)
    )
    H_plot = np.log10(H[mask_0])
    V_plot = np.log10(V[mask_0])
    E_plot = np.log10(E[mask_0])
    P_plot = P[mask_0]
    c = np.log10(alpha)
    # plane: x + y - z + c = 0
    a_plane = 1
    b_plane = 1
    c_plane = -1
    d_plane = c
    normal = np.array([a_plane, b_plane, c_plane])
    normal_norm2 = np.sum(normal**2)
    # orthogonal projections
    pts = np.vstack([H_plot, V_plot, E_plot]).T
    signed_dist = (
        a_plane*pts[:,0] +
        b_plane*pts[:,1] +
        c_plane*pts[:,2] +
        d_plane
    ) / normal_norm2
    proj = pts - signed_dist[:,None] * normal[None,:]
    x_min, x_max = proj[:,0].min(), proj[:,0].max()# H_plot.min(), H_plot.max()
    y_min, y_max = proj[:,1].min(), proj[:,1].max()# V_plot.min(), V_plot.max()
    z_min, z_max = proj[:,2].min(), proj[:,2].max()# E_plot.min(), E_plot.max()
    Hx, Vy = np.meshgrid(
        np.linspace(x_min, x_max, 150),
        np.linspace(y_min, y_max, 150)
    )
    Ez = Hx + Vy + np.log10(alpha)
    Ez = np.where((Ez >= z_min) & (Ez <= z_max),Ez,np.nan)
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    # plane
    ax.plot_wireframe(
        Hx,
        Vy,
        Ez,
        color="gray",
        linewidth=0.5,
        alpha=0.5
    )
    # projected points ON plane
    sc_proj = ax.scatter(
        proj[:,0],
        proj[:,1],
        proj[:,2],
        c=P_plot,
        cmap="viridis",
        norm=LogNorm(),
        s=15,
        alpha=0.95
    )
    # labels
    ax.set_xlabel("log10(H)")
    ax.set_ylabel("log10(V)")
    ax.set_zlabel("log10(E)")
    ax.set_title(
        "Orthogonal projection of hydro plants onto physical manifold"
    )
    # consistent colorbar
    cbar = fig.colorbar(sc_proj, ax=ax, shrink=0.7)
    cbar.set_label("Installed capacity P")
    plt.tight_layout()
    plt.show()
plot_projection_to_plane(alpha)

"""
Regressions
"""

# final dataframe with all the data needed
Hydropower_modeling_plantlevel = JRC_DB_complete.copy()
Hydropower_modeling_plantlevel["qi [m3/s]"] = np.nan
Hydropower_modeling_plantlevel["qi_quantile"] = np.nan

# HROR regression
save_hror_reg_plots = SAVE_PLOTS # change to True/False if needed
hror_reg_plot_dir = get_plot_dir("hror_regression", save_hror_reg_plots)

def x_of_qi(q_sorted, qi):
    """
    Compute x(qi) = mean(min(q/qi, 1))
    q_sorted: 1D array (time series of one plant)
    qi: scalar (design dischargerate)
    """
    return np.mean(np.minimum(q_sorted / qi, 1.0))

def dx(q_sorted, qi, x_target):
    """
    Root function: x(qi) - x_target
    """
    return x_of_qi(q_sorted, qi) - x_target

def find_qi(q_sorted, x_target):
    """
    find qi, which yields x_target
    """
    lb = max(q_sorted.min(), 1e-9)
    ub = 1000 * q_sorted.max() # if f_ub positive -> x_target can not be reached and ub has to be increased, to decrase the lowest reachable x until below x_target
    f_lb = dx(q_sorted, lb, x_target) # dx(lb) should yield a value of x=1 and therfore a x-x_target which is positive
    f_ub = dx(q_sorted, ub, x_target) # dx(ub) should yiels a value of x<<1 and therefore x-x_target will be smaller than f_lb if not negative -> to find qi f_ub has to be <=0
    if np.isfinite(f_lb) and np.isfinite(f_ub) and f_lb * f_ub < 0:
        try:
            sol = root_scalar(lambda qi: dx(q_sorted, qi, x_target),bracket=[lb, ub],method="brentq")
            if sol.converged:
                return sol.root
        except Exception:
            print("not converged")
            pass
    # If we over estimate generation and we can't match x_target even with highest qi, we take upper bound
    if f_lb > 0 and f_ub > 0:
        print("qi = ub")
        return ub
    # if we are lacking plants and even with x=1 can't match generation we are closest with f_lb -> with scaled capacity this should never occur
    return lb

def qi2p(qi,Q,capacities):
    P_country = (capacities * np.minimum(Q / qi, 1.0)).sum(axis=1)
    return P_country

def country_power_from_x(x_target,Q,Q_sorted,capacities):
    """
    Q shape: (time, plant)
    Q_sorted shape: (time, plant)
    capacities shape: (plant,)
    """
    qi = np.array([find_qi(Q_sorted[:, i],x_target)for i in range(Q.shape[1])])
    P_country = qi2p(qi,Q,capacities)
    # P_plants = capacities * np.minimum(Q / qi, 1.0)
    # P_country = P_plants.sum(axis=1)
    return P_country, qi

def mse_x(x_target,Q,Q_sorted,capacities,P_real):
    P_model, _ = country_power_from_x(x_target,Q,Q_sorted,capacities)
    err = P_model - P_real
    return np.mean(err**2)

split_frac = 0.7
rng = np.random.default_rng(42)

# country loop HROR
for c in HROR_countries:#["CH"]:#
    print(f"\nProcessing HROR {c}...")
    # load country data
    energy_country = (daily_dict[c].set_index("date").sort_index())
    plants_country = JRC_DB_complete[(JRC_DB_complete["country_code"]==c) & (JRC_DB_complete["type"]=="HROR")].copy()
    plant_ids = plants_country["id"].astype(str).to_numpy()
    Q_country = ERA_full_plants.sel(plant_id=plant_ids)
    # split training set
    days = energy_country.index
    train_mask = rng.random(len(days)) < split_frac
    train_days = days[train_mask]
    test_days  = days[~train_mask]
    P_train_real = (energy_country.loc[train_days, "daily_avg_MW"].sort_index())
    P_test_real = (energy_country.loc[test_days, "daily_avg_MW"].sort_index())
    Q_train = Q_country.sel(time=train_days)
    Q_test  = Q_country.sel(time=test_days)
    Q_train_sorted = np.sort(Q_train.values, axis=0)
    # find full load fraction x and qi
    result = minimize_scalar(mse_x,bounds=(0,1),method="bounded",args=(Q_train.values,Q_train_sorted,plants_country["scaled_capacity_MW"].values,P_train_real.values))
    x_opt = result.x
    P_model_train, qi = country_power_from_x(x_opt,Q_train.values,Q_train_sorted,plants_country["scaled_capacity_MW"].values)
    quantiles = np.empty(len(qi))
    for i in range(len(qi)):
        quantiles[i] = (np.searchsorted(Q_train_sorted[:, i],qi[i],side="right") / Q_train_sorted.shape[0])
    qi_series = pd.Series(qi,index=plants_country["id"].astype(str))
    quantile_series = pd.Series(quantiles,index=plants_country["id"].astype(str))
    # add modeling data to main database
    mask = (Hydropower_modeling_plantlevel["id"].astype(str).isin(qi_series.index))
    Hydropower_modeling_plantlevel.loc[mask,"qi [m3/s]"] = (Hydropower_modeling_plantlevel.loc[mask, "id"].astype(str).map(qi_series))
    Hydropower_modeling_plantlevel.loc[mask,"qi_quantile"] = (Hydropower_modeling_plantlevel.loc[mask, "id"].astype(str).map(quantile_series))
    # analysis
    P_model_train = pd.Series(P_model_train, index=P_train_real.index)
    P_model_test = qi2p(qi,Q_test.values,plants_country["scaled_capacity_MW"].values)
    P_model_test = pd.Series(P_model_test, index=P_test_real.index)
    
    if save_hror_reg_plots:
        fig, ax = plt.subplots(figsize=(24, 4))
        ax.plot(P_train_real, label="Real")
        ax.plot(P_model_train, label="Model")
        ax.set_xlabel("Date")
        ax.set_ylabel("Avg MW")
        ax.legend()
        ax.set_title(f"{c} - HROR Generation Model: Training days")
        fig.savefig(hror_reg_plot_dir / f"hror_{c}_train_timeseries.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(24, 4))
        ax.plot(P_test_real, label="Real")
        ax.plot(P_model_test, label="Model")
        ax.set_xlabel("Date")
        ax.set_ylabel("Avg MW")
        ax.legend()
        ax.set_title(f"{c} - HROR Generation Model: Testing days")
        fig.savefig(hror_reg_plot_dir / f"hror_{c}_test_timeseries.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6,6))
        x = P_test_real.values
        y = P_model_test.values
        ax.scatter(x, y, alpha=0.4)
        lims = [min(x.min(), y.min()),max(x.max(), y.max())]
        ax.plot(lims, lims, '--', color='black')
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Real power (MW)")
        ax.set_ylabel("Model power (MW)")
        ax.set_title(f"{c} HROR test: log-log parity")
        ax.grid(True, which="both", ls="--", alpha=0.3)
        fig.savefig(hror_reg_plot_dir / f"hror_{c}_loglog_test.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        
# HDAM regression 

# final result
Hydropower_modeling_plantlevel["d2e [MWh/m3]"] = np.nan 

# the beta method is the old approach to produce more realistic solutions, which has been improved on and tremains only as documantation
# by default the beta method is not computed as it is time consuming and only serves as a comparison to the new method
# to see old method set RUN_BETA_METHOD = True
RUN_BETA_METHOD = True
if RUN_BETA_METHOD:
    Hydropower_modeling_plantlevel_beta = Hydropower_modeling_plantlevel.copy()
    save_hdam_beta_plots = SAVE_PLOTS # change to True/False if needed
    hdam_beta_plot_dir = get_plot_dir("hdam_beta", save_hdam_beta_plots)
    
save_hdam_reg_plots = SAVE_PLOTS # change to True/False if needed
hdam_reg_plot_dir = get_plot_dir("hdam_regression", save_hdam_reg_plots)

def solve_d2e(X, y, est, beta):
    """
    Parameters
        X : Discharge (time, plamts)
        y : energy inflow (time)
        est : estimated d2e (plants)
        beta : parameter to scale bounds based on est
    Returns 
        d2e: lsq solution for d2e (plants)
        y_pred: predicted energy inflow (time)
        rss: squared errors
    """
    if beta == 1:
        d2e = est.copy()
        y_pred = X @ d2e
        rss = np.sum((y - y_pred)**2)
        return d2e, y_pred, rss
    lower = beta * est
    if beta > 0:
        upper = est / beta
    else:
        upper = np.full_like(est, np.inf)
    res = lsq_linear(X, y, bounds=(lower, upper))
    d2e = res.x
    y_pred = X @ d2e
    rss = np.sum((y - y_pred)**2)
    return d2e, y_pred, rss

def evaluate_solution(d2e, est, beta, y, y_pred, y_test=None, y_test_pred=None):
    # relative error
    rel_err = np.sqrt(np.sum((y - y_pred)**2) / np.sum(y**2))
    if y_test is not None and y_test_pred is not None and len(y_test) > 0:
        rel_err_test = np.sqrt(np.sum((y_test - y_test_pred)**2) / np.sum(y_test**2))
    else:
        rel_err_test = np.nan
    # constraint activity
    lower_active = np.isclose(d2e, beta * est, rtol=1e-9)
    upper_active = np.isclose(d2e, (1/beta)*est, rtol=1e-9) if beta > 0 else np.zeros_like(d2e, dtype=bool)
    frac_active = (lower_active | upper_active).mean()
    # physical range check (1m – 2000m equivalent)
    alpha = 2.3792016331814856
    d2e_min = 1 * alpha / 1e6
    d2e_max = 2000 * alpha / 1e6
    unphysical = ((d2e < d2e_min) | (d2e > d2e_max)).mean()
    return {
        "rel_err": rel_err,
        "rel_err_test": rel_err_test,
        "frac_active": frac_active,
        "unphysical_frac": unphysical
    }

def beta_sweep(X, y, X_test, y_test, est, n=50):
    betas = np.linspace(0.0, 1.0, n)
    results = []
    for beta in betas:
        d2e, y_pred, rss = solve_d2e(X, y, est, beta)
        if X_test is not None and len(X_test) > 0:
            y_test_pred = X_test @ d2e
            metrics = evaluate_solution(d2e, est, beta, y, y_pred, y_test, y_test_pred)
        else:
            y_test_pred = None
            metrics = evaluate_solution(d2e, est, beta, y, y_pred)
        results.append({
            "beta": beta,
            **metrics
        })
    return pd.DataFrame(results)

def plot_beta_tradeoff(df, country):
    # 1. beta_min = first beta with no unphysical values
    idx_beta_min = df[df["unphysical_frac"] == 0].index[0]
    beta_min = df.loc[idx_beta_min, "beta"]
    # 2. restrict to beta >= beta_min
    df_valid = df.loc[idx_beta_min:].copy()
    # 3. compute score for beta1 = rel_err*frac_active/beta
    df_valid["score1"] = (
        df_valid["rel_err"]
        * df_valid["frac_active"]
        / df_valid["beta"]
    )
    formula1 = r"$\beta_1 = \frac{\mathrm{rel\_err} \cdot f_{\mathrm{active}}}{\beta}$"
    # 4. compute score for beta2 = rel_err/(beta*(1-frac_active))
    df_valid["score2"] = (
        df_valid["rel_err"]
        / (1-df_valid["frac_active"])
        / df_valid["beta"]
    )
    formula2 = r"$\beta_2 = \frac{\mathrm{rel\_err}}{\beta (1 - f_{\mathrm{active}})}$"
    # 5. find best beta
    best_idx1 = df_valid["score1"].idxmin()
    best_beta1 = df.loc[best_idx1, "beta"]
    best_err1 = df.loc[best_idx1, "rel_err"]
    best_idx2 = df_valid["score2"].idxmin()
    best_beta2 = df.loc[best_idx2, "beta"]
    best_err2 = df.loc[best_idx2, "rel_err"]  
    
    fig, ax1 = plt.subplots(figsize=(12, 5))
    if "rel_err_test" in df.columns and not df["rel_err_test"].isna().all():
        l_test, = ax1.plot(df["beta"], df["rel_err_test"], color="gray", linestyle="--", label="Relative RMSE (test)")
    # main curve
    l1, = ax1.plot(df["beta"], df["rel_err"], label="Relative RMSE")#ax1.plot(df["beta"], df["rel_err"])
    ax1.set_xlabel("beta")
    ax1.set_ylabel("Relative Error")
    ax1.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    # secondary axis
    ax2 = ax1.twinx()
    l2, = ax2.plot(df["beta"], df["frac_active"], linestyle="--", label="Fraction Active Constraints")#ax2.plot(df["beta"], df["frac_active"], linestyle="--")
    l3, = ax2.plot(df["beta"], df["unphysical_frac"], linestyle=":", label="Fraction Unphysical")#ax2.plot(df["beta"], df["unphysical_frac"], linestyle=":")
    ax2.set_ylabel("Fractions")
    # highlight
    ax1.axvline(beta_min, linestyle=":",color="green", linewidth=1,label="beta_min")
    ax1.scatter(best_beta1, best_err1, s=30, color="red", label=formula1)#"Beta 1: rel_err*frac_active/beta")
    ax1.scatter(best_beta2, best_err2, s=30, color="green", label=formula2)#"Beta 2: rel_err/(beta*(1-frac_active))")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles = handles1 + handles2
    labels = labels1 + labels2
    ax1.legend(handles, labels, loc="center left",bbox_to_anchor=(1.10, 0.82), borderaxespad=0)#loc="best")
    plt.tight_layout(rect=[0, 0, 0.8, 1])
    plt.title(f"Tradeoff Analysis - {country}")
    # to show instead of saving change here
    fig.savefig(hdam_beta_plot_dir / f"hdam_{country}_Tradeoff Analysis.png",dpi=200,bbox_inches="tight")
    plt.close(fig)
    #plt.show()
    print(f"beta_min: {beta_min}")
    print(f"beta1: {best_beta1}")
    print(f"beta2: {best_beta2}")
    return best_beta1, best_beta2, beta_min

def plot_diagnostics(results, country):
    n_rows = len(results)
    n_cols = 3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows), squeeze=False)
    fig.subplots_adjust(hspace=0.5, top=0.92)
    for row_idx, (name, res) in enumerate(results.items()):
        beta = res["beta"]
        y_pred = res["y_pred"]
        y_true = res["y"]
        est = res["est"]
        d2e = res["d2e"]
        label = f"{name} (β={beta:.3g})"
        # --- 1. Timeline ---
        ax = axes[row_idx, 0]#axes[0]
        ax.plot(y_true, label="Actual (entso-e)")
        ax.plot(y_pred, label="Predicted", linestyle="--")
        ax.set_title("Actual vs Predicted Energy Inflow")
        ax.set_xlabel("Weeks")
        ax.set_ylabel("Energy Inflow [MWh]")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)
        # --- 2. Scatter y_pred vs y_true ---
        ax = axes[row_idx, 1]#axes[1]
        ax.scatter(y_true, y_pred, alpha=0.6)
        ax.plot([min(y_true), max(y_true)],[min(y_true), max(y_true)],linestyle="--")
        ax.set_title("Energy Inflow Regression")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.grid(True, linestyle="--", alpha=0.5)
        # --- 3. d2e vs est ---
        ax = axes[row_idx, 2]#axes[2]
        ax.scatter(est, d2e, alpha=0.6, label="d2e vs est")
        ax.set_title("d2e vs estimated d2e")
        ax.set_xlabel("est")
        ax.set_ylabel("d2e")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
        # place subtitle text slightly above the row    
        pos_top = axes[row_idx, 0].get_position()
        y_pos = pos_top.y1 + 0.03    
        fig.text(0.5, y_pos,label,ha="center",va="center",fontsize=14,fontweight="bold")
    fig.suptitle(f"Diagnostics - {country}", fontsize=18)
    # to show instead of saving change here
    fig.savefig(hdam_beta_plot_dir / f"hdam_{country}_Diagnostics.png",dpi=200,bbox_inches="tight")
    plt.close(fig)
    #plt.show()
    
# new apporach for HDAM regression functions above used for old method
def build_confidence_bounds_calibrated(est,classes,country_estimate_calibration):
    """
    est: d2e estimates based on dam_height_m*alpha/1000000
    classes 
        0: from JRC -> very reliable dam_height, yet small deviations possible due to physical interpretation
        1: from physical model E/(V*alpha) -> almost as reliable as 0, but slight deviations from physical model considered
        2: from power-capacity estimation model, while either E, or V was available -> quite unreliable. but etsimate might be in a good order of magnitude
        3: from power-capacity estimation model -> very unreliable, ideally not constrained but defined by regression
    country_estimate_calibration: E_tot/E_est -> represents the fraction of actual reported Energy Inflow over the estimated inflow using the d2e estimates
        -> the calibration corrects for an observed inaccuracy of the d2e estimates, which is not neccessairily connected to dam_height deviations
        
    This function allows to include information about the performance of the estimates to calibrate the confidence intervalls
    """
    est_calibrated = est*country_estimate_calibration
    #physical bounds
    d2e_max = 2000*alpha/1000000 # 2000m
    d2e_min = 2*alpha/1000000 # 2m
    # initialize bounds
    lower = np.empty_like(est)
    upper = np.empty_like(est)
    # depending on how the dam_height_m data was obtained we trust the d2e_estimate more or less.
    # so we use this to keep the solution close to good estimates and avoid constraining the solution to bad estimates
    confidence_factor = {
        0: 0.90,   # not too far off
        1: 0.75,   # in the range
        2: 0.50,   # similar
        3: 0.33    # similar magnitude: None for physical bounds only
    }
    for i, cls in enumerate(classes):
        conf = confidence_factor[cls]
        if conf is None:
            lower[i] = d2e_min
            upper[i] = d2e_max
        else:
            lower[i] = max(min(est[i], est_calibrated[i])*conf, d2e_min)
            upper[i] = min(max(est[i], est_calibrated[i])/conf, d2e_max)
    return lower, upper

def regression_result(X,y,d2e):
    y_pred = X @ d2e
    rel_rmse = np.sqrt(np.sum((y - y_pred)**2) / np.sum(y**2))
    return y_pred, rel_rmse

def solve_d2e_confidence_calibrated(X,y,est,classes,country_estimate_calibration):
    lower, upper = build_confidence_bounds_calibrated(est,classes,country_estimate_calibration)
    res = lsq_linear(X,y,bounds=(lower, upper))
    d2e = res.x
    y_pred, rel_rmse = regression_result(X,y,d2e)
    return d2e, y_pred, rel_rmse

def plot_country_method_comparison(country,est,d2e_beta,d2e_conf,classes,beta,country_calibration,rel_rmse_beta,rel_rmse_conf):
    class_colors = {
        0: "green",
        1: "turquoise",
        2: "orange",
        3: "red",
    }
    conf_factor = {
        0: 0.90,
        1: 0.75,
        2: 0.50,
        3: 0.33,
    }
    ratio_beta = d2e_beta / est
    ratio_conf = d2e_conf / est

    fig, ax = plt.subplots(figsize=(12,8))
    ax.set_xscale("log")
    # reference lines
    ax.axvline(1,color="black",lw=2,label="d2e estimate")
    ax.axvline(country_calibration,color="black",linestyle="--",lw=2,label="calibrated estimate")
    ax.legend(loc="upper right",frameon=True)
    # separator
    ax.axhline(4, color="black")
    # BETA METHOD
    y_beta_points = 4.6
    for cls in range(4):
        mask = classes == cls
        ax.scatter(
            ratio_beta[mask],
            np.full(mask.sum(), y_beta_points),
            color=class_colors[cls],
            alpha=0.4,
            s=40-6*cls,
        )
    ax.hlines(
        5.2,
        beta,
        1/beta,
        color="blue",
        lw=8,
    )
    ax.text(
        1,
        5.25,
        f" beta={beta:.2f} (100%)",
        va="bottom",
        ha="center"
    )
    ax.text(
        0.02,
        0.95,
        f"Beta method\nrelRMSE={rel_rmse_beta:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=12,
    )
    # CONFIDENCE METHOD
    y_conf_points = 3
    for cls in range(4):
        mask = classes == cls
        ax.scatter(
            ratio_conf[mask],
            np.full(mask.sum(), y_conf_points),
            color=class_colors[cls],
            alpha=0.4,
            s=30-3*cls,
        )
    bar_y = [2.4,1.8,1.2,0.6]
    for cls,y in zip([0,1,2,3],bar_y):
        conf = conf_factor[cls]
        low = min(1, country_calibration)*conf
        high = max(1, country_calibration)/conf
        frac = (classes == cls).mean()*100
        ax.hlines(
            y,
            low,
            high,
            color=class_colors[cls],
            lw=8,
        )
        ax.text(
            1,
            y+0.05,
            f"class {cls} conf={conf:.2f} ({frac:.0f}%)",
            va="bottom",
            ha="center"
        )
    ax.text(
        0.02,
        0.59516129,
        f"Confidence method\nrelRMSE={rel_rmse_conf:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=12,
    )
    # cosmetics
    # collect all x-values that should be visible
    xmin_candidates = [beta,min(1, country_calibration) * min(conf_factor.values())]
    xmax_candidates = [1 / beta,max(1, country_calibration) / min(conf_factor.values())]
    xmin = min(xmin_candidates)
    xmax = max(xmax_candidates)
    # add margin for log scale
    ax.set_xlim(xmin / 1.5, xmax * 1.5)
    ax.set_ylim(0,6.2)
    ax.set_yticks([])
    ax.set_xlabel("d2e / estimated d2e")
    ax.set_title( f"{country} - Beta vs Confidence Method")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig.savefig(hdam_beta_plot_dir / f"hdam_{country}_method_comparison.png",dpi=200,bbox_inches="tight")
    plt.close(fig)
    
def plot_country_rmse_comparison(comparison_df):
    beta_df = (comparison_df[comparison_df.method=="beta"].set_index("country"))
    conf_df = (comparison_df[comparison_df.method=="confidence"].set_index("country"))
    common = beta_df.index.intersection(conf_df.index)
    fig, ax = plt.subplots(figsize=(8,8))
    for country in common:
        x = beta_df.loc[country,"rel_rmse"]
        y = conf_df.loc[country,"rel_rmse"]
        capacity = HDAM_power_capacity[country][0]
        size = 20 + 600*(capacity/25500.75)
        ax.scatter(
            x,
            y,
            s=size,
            alpha=0.7,
        )
        ax.text(
            x,
            y,
            country,
            fontsize=8,
            va="center",
            ha="left"
        )
    lims = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(
        lims,
        lims,
        "--",
        color="black",
    )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Beta method relRMSE")
    ax.set_ylabel("Confidence method relRMSE")
    ax.set_title("Country Comparison\nsize = maximal power generation")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(hdam_beta_plot_dir / "HDAM_country_method_comparison.png",dpi=200,bbox_inches="tight")
    plt.close(fig)
    
# from df_estimated we can reconstruct the class of how we got the dam_height_m data
class_map = (df_estimated.set_index("id")["dam_height_m"])
# initialize metrics
comparison_rows = []
# country regression loop
for c in HDAM_countries:#["CH"]:#
    print(f"\nProcessing HDAM {c}...")
    # load country data
    energy_country = weekly_dict[c].set_index("week_start").sort_index()
    plants_country = JRC_DB_complete[(JRC_DB_complete["country_code"]==c) & (JRC_DB_complete["type"]=="HDAM")].copy()
    plant_ids = plants_country["id"].astype(str).to_numpy()
    Q_country = ERA_weekly_m3.sel(plant_id=plant_ids)
    d2e_estimate_country = plants_country["d2e_estimate"].to_numpy()
    classes = (plants_country["id"].astype(str).map(class_map).to_numpy())
    # split training set
    weeks = energy_country.index
    train_mask = rng.random(len(weeks)) < split_frac
    train_weeks = weeks[train_mask]
    test_weeks = weeks[~train_mask]
    E_train_real = (energy_country.loc[train_weeks, "energy_inflow_MWh"].sort_index()).to_numpy()
    E_test_real = (energy_country.loc[test_weeks, "energy_inflow_MWh"].sort_index()).to_numpy()
    Q_train = Q_country.sel(time=train_weeks).values
    Q_test  = Q_country.sel(time=test_weeks).values
    # estimated energy inflow based on d2e_estimated which is just based on Dam Height
    E_est = (Q_country.sel(time=weeks).values*d2e_estimate_country).sum(axis=1)
    E_tot = (energy_country.loc[weeks, "energy_inflow_MWh"].sort_index()).to_numpy()
    # since in some countries the estimated d2e values yield bad Energy predictions, we calibrate this country bias while respecting the original estimate as a possible solution
    country_estimate_calibration = E_tot.sum()/E_est.sum()
    # actual regression
    X = Q_train 
    y = E_train_real
    X_test = Q_test
    y_test = E_test_real
    
    # run regression with plantspecific bounds based on confidence in estimates
    # with calibration
    d2e_conf, y_pred_conf_train, rel_rmse_conf_train = (solve_d2e_confidence_calibrated(X,y,d2e_estimate_country,classes,country_estimate_calibration))
    y_pred_conf_test, rel_rmse_conf_test = regression_result(X_test,y_test,d2e_conf)
    # mean deviation can help compare to beta method and give insight to how many plants are unbounded
    
    d2e_conf_series = pd.Series(d2e_conf, index=plant_ids, name="d2e [MWh/m3]")
    mask = (Hydropower_modeling_plantlevel["id"].astype(str).isin(d2e_conf_series.index))
    Hydropower_modeling_plantlevel.loc[mask,"d2e [MWh/m3]"] = (Hydropower_modeling_plantlevel.loc[mask, "id"].astype(str).map(d2e_conf_series))
    
    E_pred = (Q_country.sel(time=weeks).values*d2e_conf).sum(axis=1)
    E_train = (Q_train*d2e_conf).sum(axis=1)
    E_test = (Q_test*d2e_conf).sum(axis=1)
    
    comparison_rows.append({
        "country": c,
        "method": "confidence",
        "rel_rmse": rel_rmse_conf_test,
        "country_calibration": country_estimate_calibration
        })
    
    if RUN_BETA_METHOD:
        # run regression over several beta values
        beta_sweep_c = beta_sweep(X, y, X_test, y_test, d2e_estimate_country, n=101)
        # generate beta sweep plot and select beta selection criteria
        best_beta1, best_beta2, beta_min = plot_beta_tradeoff(beta_sweep_c, c)
        betas_test={
            "unbounded": 0,
            "beta_min": beta_min,
            "best_beta2": best_beta2,
            "best_beta1": best_beta1,
        }
        betas_results = {}
        for name, b in betas_test.items():
            d2e, y_pred, rss = solve_d2e(X, y, d2e_estimate_country, b)
            betas_results[name] = {
                "beta": b,
                "y_pred": y_pred,
                "y": y,
                "d2e": d2e,
                "est": d2e_estimate_country
            }
        d2e_regression = betas_results["best_beta2"]["d2e"]
        y_pred_beta_test, rel_rmse_beta_test = regression_result(X_test,y_test,d2e_regression)
        d2e_series = pd.Series(d2e_regression, index=plant_ids, name="d2e [MWh/m3]")
        mask = (Hydropower_modeling_plantlevel_beta["id"].astype(str).isin(d2e_series.index))
        Hydropower_modeling_plantlevel_beta.loc[mask,"d2e [MWh/m3]"] = (Hydropower_modeling_plantlevel_beta.loc[mask, "id"].astype(str).map(d2e_series))
        # E_train = (Q_train*d2e_series).sum(axis=1)
        # E_test = (Q_country.test*d2e_series).sum(axis=1)
        # analysis
        plot_diagnostics(betas_results, c)
        # add comparison data
        comparison_rows.append({
            "country": c,
            "method": "beta",
            "beta": best_beta2,
            "rel_rmse": rel_rmse_beta_test})
        plot_country_method_comparison(
            country=c,
            est=d2e_estimate_country,
            d2e_beta=d2e_regression,
            d2e_conf=d2e_conf,
            classes=classes,
            beta=best_beta2,
            country_calibration=country_estimate_calibration,
            rel_rmse_beta=rel_rmse_beta_test,
            rel_rmse_conf=rel_rmse_conf_test)
    
    if save_hdam_reg_plots:
        # plot result if estimated d2e are applied directly - timeline
        fig, ax = plt.subplots(figsize=(24, 4))
        ax.plot(E_tot, label="Real")
        ax.plot(E_est, label="Estimated")
        ax.set_xlabel("weeks")
        ax.set_ylabel("Energy inflow MWh")
        ax.legend()
        ax.set_title(f"{c} - HDAM Inflow with estimated d2e based on Dam Height")
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_estimated_timeseries.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # plot result if estimated d2e are applied directly - scatter
        fig, ax = plt.subplots(figsize=(6,6))
        x = E_tot
        y = E_est
        ax.scatter(x, y, alpha=0.4)
        lims = [min(x.min(), y.min()),max(x.max(), y.max())]
        ax.plot(lims, lims, '--', color='black')
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Real energy inflow (MWh)")
        ax.set_ylabel("Estimated energy inflow (MWh)")
        ax.set_title(f"{c} - HDAM Inflow with estimated d2e: log-log parity")
        ax.grid(True, which="both", ls="--", alpha=0.3)
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_loglog_estimated.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # plot result with found d2e - timeline
        fig, ax = plt.subplots(figsize=(24, 4))
        ax.plot(E_tot, label="Real")
        ax.plot(E_pred, label="Predicted")
        ax.set_xlabel("weeks")
        ax.set_ylabel("Energy inflow MWh")
        ax.legend()
        ax.set_title(f"{c} - HDAM Inflow with d2e based on Regression")
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_predicted_timeseries.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # plot result with found d2e - scatter
        fig, ax = plt.subplots(figsize=(6,6))
        x = E_tot
        y = E_pred
        ax.scatter(x, y, alpha=0.4)
        lims = [min(x.min(), y.min()),max(x.max(), y.max())]
        ax.plot(lims, lims, '--', color='black')
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Real energy inflow (MWh)")
        ax.set_ylabel("Predicted energy inflow (MWh)")
        ax.set_title(f"{c} - HDAM Inflow with d2e: log-log parity")
        ax.grid(True, which="both", ls="--", alpha=0.3)
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_loglog_predicted.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # plot test result with found d2e - timeline
        fig, ax = plt.subplots(figsize=(24, 4))
        ax.plot(E_test_real, label="Real")
        ax.plot(E_test, label="Predicted")
        ax.set_xlabel("weeks")
        ax.set_ylabel("Energy inflow MWh")
        ax.legend()
        ax.set_title(f"{c} - HDAM Inflow with d2e on test data\n"
                     f"relRMSE={rel_rmse_conf_test:.3f}")
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_predicted_timeseries_testdata.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # # plot train result with found d2e - timeline
        # fig, ax = plt.subplots(figsize=(24, 4))
        # ax.plot(E_train_real, label="Real")
        # ax.plot(E_train, label="Predicted")
        # ax.set_xlabel("weeks")
        # ax.set_ylabel("Energy inflow MWh")
        # ax.legend()
        # ax.set_title(f"{c} - HDAM Inflow with d2e on train data")
        # fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_predicted_timeseries_traindata.png",dpi=200,bbox_inches="tight")
        # plt.close(fig)
        # plot test result with found d2e - scatter
        fig, ax = plt.subplots(figsize=(6,6))
        x = E_test_real
        y = E_test
        ax.scatter(x, y, alpha=0.4)
        lims = [min(x.min(), y.min()),max(x.max(), y.max())]
        ax.plot(lims, lims, '--', color='black')
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Real energy inflow (MWh)")
        ax.set_ylabel("Predicted energy inflow (MWh)")
        ax.set_title(f"{c} - HDAM Inflow with d2e: log-log parity on testdata\n"
                     f"relRMSE={rel_rmse_conf_test:.3f}")
        ax.grid(True, which="both", ls="--", alpha=0.3)
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_loglog_predicted_testdata.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
        # # plot train result with found d2e - scatter
        # fig, ax = plt.subplots(figsize=(6,6))
        # x = E_train_real
        # y = E_train
        # ax.scatter(x, y, alpha=0.4)
        # lims = [min(x.min(), y.min()),max(x.max(), y.max())]
        # ax.plot(lims, lims, '--', color='black')
        # ax.set_xscale("log")
        # ax.set_yscale("log")
        # ax.set_xlabel("Real energy inflow (MWh)")
        # ax.set_ylabel("Predicted energy inflow (MWh)")
        # ax.set_title(f"{c} - HDAM Inflow with d2e: log-log parity on traindata")
        # ax.grid(True, which="both", ls="--", alpha=0.3)
        # fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_loglog_predicted_traindata.png",dpi=200,bbox_inches="tight")
        # plt.close(fig)
        # plot d2e vs estimated d2e scatter plot
        fig, ax = plt.subplots(figsize=(6,6))
        ax.scatter(d2e_estimate_country, d2e_conf, alpha=0.6, label="d2e vs estimate")
        ax.set_xlabel("estimated d2e")
        ax.set_ylabel("d2e")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_title(f"{c} - d2e vs estimated d2e")
        fig.savefig(hdam_reg_plot_dir / f"hdam_{c}_d2e_estimation_deviation.png",dpi=200,bbox_inches="tight")
        plt.close(fig)

# save Hydropower_modeling_plantlevel without nuts aggregation
Hydropower_modeling_plantlevel.to_csv("../output/Hydropower_modeling_plantlevel_nonuts.csv", index=True)
        
comparison_df = pd.DataFrame(comparison_rows)
if save_hdam_beta_plots and RUN_BETA_METHOD:        
    # comparison plot of rel_RMSE per method in loglog
    plot_country_rmse_comparison(comparison_df)
        
"""
Aggregation to nuts
"""
# load nuts shapes
nuts = gpd.read_file("../inputs/nuts/NUTS_RG_10M_2024_4326.gpkg")
nuts16 = gpd.read_file("../inputs/nuts/NUTS_RG_10M_2016_4326.gpkg")
nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
nuts = gpd.pd.concat([nuts, nutsUK])

def get_plant_to_nuts3(df, nuts_gdf):
    gdf_plants = gpd.GeoDataFrame(df.copy(),geometry=gpd.points_from_xy(df["lon"], df["lat"]),crs="EPSG:4326")
    nuts3 = nuts_gdf[nuts_gdf["LEVL_CODE"] == 3].copy()
    # --- projected version for nearest ---
    nuts3_proj = nuts3.to_crs("EPSG:3035")
    # --- result container ---
    plant_to_region = pd.Series(index=gdf_plants.index, dtype="object")
    # --- loop over countries ---
    countries = gdf_plants["country_code"].dropna().unique()
    for c in countries:
        # --- filter plants ---
        plants_c = gdf_plants[gdf_plants["country_code"] == c]
        # --- filter NUTS3 for this country ---
        nuts_c = nuts3[nuts3["CNTR_CODE"] == c]
        nuts_c_proj = nuts3_proj[nuts3_proj["CNTR_CODE"] == c]
        if nuts_c.empty:
            print(f"Warning: no NUTS3 regions for {c}")
            continue
        # --- spatial join (within) ---
        joined = gpd.sjoin(
            plants_c,
            nuts_c[["NUTS_ID", "geometry"]],
            how="left",
            predicate="within"
        ).drop(columns="index_right")
        # --- find missing ---
        missing_mask = joined["NUTS_ID"].isna()
        if missing_mask.any():
            plants_missing = joined.loc[missing_mask]
            nearest = gpd.sjoin_nearest(
                plants_missing[["geometry"]].to_crs("EPSG:3035"),
                nuts_c_proj,
                how="left"
            )
            nearest.index = plants_missing.index
            joined.loc[missing_mask, "NUTS_ID"] = nearest["NUTS_ID"]
        # --- store result ---
        plant_to_region.loc[joined.index] = joined["NUTS_ID"]
    return plant_to_region

def aggregate_to_nuts(df,nuts_gdf,type_col="type"):
    """
    Aggregate plant-level dataframe to NUTS regions.
    Rules:
    - identical values within group -> keep value
    - numeric columns -> sum
      (but return NaN if any value in group is NaN)
    - differing non-numeric values -> NaN
    Parameters
    df : Plant-level dataframe.
    nuts_gdf : GeoDataFrame of nuts regions
    """
    def aggregate_column(s):
        # any missing
        if s.isna().any():
            return np.nan
        # numeric -> sum
        if pd.api.types.is_numeric_dtype(s):
            return s.sum()
        # all identical non-numeric -> keep value
        if s.nunique() == 1:
            return s.iloc[0]
        # non-numeric and differing
        return np.nan
    df = df.copy()
    df["plants"] = 1
    agg = (df.groupby(["NUTS_ID",type_col], dropna=False).agg(aggregate_column).reset_index())
    # filter for nuts3 regions
    nuts3 = nuts_gdf[nuts_gdf["LEVL_CODE"] == 3].copy()
    # add region name
    agg = agg.merge(nuts3[["NUTS_ID", "NAME_LATN"]].drop_duplicates(),on="NUTS_ID",how="left")
    agg = agg.rename(columns={"NAME_LATN": "region_name"})
    return agg

def add_mean_columns(df, cols, count_col="plants"):
    df = df.copy()
    for col in cols:
        df[f"{col}_mean"] = df[col] / df[count_col]
    return df

def compute_hdam_nuts3_potential(discharge_ds,plant_df):
    """
    Returns dataframe:
        NUTS_ID
        time (hourly diraggregated - assumed constant over day)
        potential_MWh
    """
    plants = plant_df.copy()
    d2e = (plants.set_index("id")["d2e [MWh/m3]"].astype(float))
    plant_ids = d2e.index.astype(str)
    Q = discharge_ds.sel(plant_id=plant_ids)
    d2e_da = xr.DataArray(d2e.values,dims=["plant_id"],coords={"plant_id": Q.plant_id})
    E_hourly = Q * d2e_da * 3600
    df = (E_hourly.to_dataframe(name="potential_MWh").reset_index())
    df["NUTS_ID"] = (df["plant_id"].astype(str).map(plants.set_index("id")["NUTS_ID"]))
    nuts3 = (df.groupby(["NUTS_ID", "time"], as_index=False)["potential_MWh"].sum())
    nuts3_wide = (nuts3.pivot(index="time",columns="NUTS_ID",values="potential_MWh").sort_index(axis=1))
    fulltime_nuts3 = nuts3_wide.loc[nuts3_wide.index.repeat(24)]
    # rows = []
    # for h in range(24):
    #     tmp = nuts3_wide.copy()
    #     tmp["time"] = (pd.to_datetime(tmp["time"]) + pd.to_timedelta(h, unit="h"))
    #     rows.append(tmp)
    # nuts3_hourly = pd.concat(rows, ignore_index=True)
    return fulltime_nuts3

def year_split(df,folder,name,y2c):
    for y in range(2080,2100):
        df.copy()
        df_y = df[df.index.year==y]
        df_y = df_y.reset_index(drop=True)
        df_y.index.name = 'time'
        if folder == "hdam_dir":
            df_y.to_csv(f"../output/HDAM csv/flow_storage_inflow/flow_storage_inflow_{name}_{y-y2c}.csv", index=True)
        if folder == "hror_dir":
            df_y.to_csv(f"../output/HROR csv/max_load/max_load_{name}_{y-y2c}.csv", index=True)


# get a mapping of each plant to a nuts3 region (might be wrong for countries which are not included, but this does not affect countries we use here)
plant_to_nuts = get_plant_to_nuts3(Hydropower_modeling_plantlevel, nuts)
# get all the NUTS ID for all levels - use this to get the plant locations per region e.g. for regional discharge
Hydropower_modeling_plantlevel["NUTS_ID"] = plant_to_nuts
Hydropower_modeling_plantlevel["NUTS2_ID"] = Hydropower_modeling_plantlevel["NUTS_ID"].str[:4] 
Hydropower_modeling_plantlevel["NUTS1_ID"] = Hydropower_modeling_plantlevel["NUTS_ID"].str[:3] 
Hydropower_modeling_plantlevel["NUTS0_ID"] = Hydropower_modeling_plantlevel["NUTS_ID"].str[:2]

# save Hydropower_modeling_plantlevel with nuts aggregation
Hydropower_modeling_plantlevel.to_csv("../output/Hydropower_modeling_plantlevel.csv", index=True)
# aggregate data to nuts3 regions (only by sum! -> is not interpretable for every column!)
Hydropower_modeling_nuts3 = aggregate_to_nuts(Hydropower_modeling_plantlevel, nuts)
# get mean values for d2e as estimate of regional distribution
Hydropower_modeling_nuts3 = add_mean_columns(Hydropower_modeling_nuts3,["d2e_estimate", "d2e [MWh/m3]"])

if RUN_BETA_METHOD:
    # also aggregate beta data
    plant_to_nuts_beta = get_plant_to_nuts3(Hydropower_modeling_plantlevel_beta, nuts)
    # get all the NUTS ID for all levels - use this to get the plant locations per region e.g. for regional discharge
    Hydropower_modeling_plantlevel_beta["NUTS_ID"] = plant_to_nuts_beta
    Hydropower_modeling_plantlevel_beta["NUTS2_ID"] = Hydropower_modeling_plantlevel_beta["NUTS_ID"].str[:4] 
    Hydropower_modeling_plantlevel_beta["NUTS1_ID"] = Hydropower_modeling_plantlevel_beta["NUTS_ID"].str[:3] 
    Hydropower_modeling_plantlevel_beta["NUTS0_ID"] = Hydropower_modeling_plantlevel_beta["NUTS_ID"].str[:2]
    # aggregate data to nuts3 regions
    Hydropower_modeling_nuts3_beta = aggregate_to_nuts(Hydropower_modeling_plantlevel_beta, nuts) 
    # get mean values for d2e as estimate of regional distribution
    Hydropower_modeling_nuts3_beta = add_mean_columns(Hydropower_modeling_nuts3_beta,["d2e_estimate", "d2e [MWh/m3]"])
           
# TO DO:
    # clean dataframe for needed data
    # get potential at plant level (HDAM inflow done)
    # aggregate to nuts3
    # create csv for HROR/HDAM/HPHS (Power capacity/storage capacity/power generation/storage inflow)
    # aggregate further to lower nuts levels
    
Hydropower_modeling_plantlevel_HDAM = Hydropower_modeling_plantlevel[Hydropower_modeling_plantlevel["type"]=="HDAM"]
HDAM_CESM_A_nuts3 = compute_hdam_nuts3_potential(CESM_A_bc,Hydropower_modeling_plantlevel_HDAM)
HDAM_CESM_B_nuts3 = compute_hdam_nuts3_potential(CESM_B_bc,Hydropower_modeling_plantlevel_HDAM)
HDAM_CESM_C_nuts3 = compute_hdam_nuts3_potential(CESM_C_bc,Hydropower_modeling_plantlevel_HDAM)
# save csv
hdam_dir = "hdam_dir"
year_split(HDAM_CESM_A_nuts3,hdam_dir,name="A",y2c=2079)
year_split(HDAM_CESM_B_nuts3,hdam_dir,name="B",y2c=2079)
year_split(HDAM_CESM_C_nuts3,hdam_dir,name="C",y2c=2079)

# save Hydropower_modeling_plantlevel with nuts aggregation
Hydropower_modeling_nuts3 = nuts[nuts["LEVL_CODE"]==3].merge(Hydropower_modeling_nuts3,on="NUTS_ID",how="left")
Hydropower_modeling_nuts3.to_csv("../output/Hydropower_modeling_nuts3.csv", index=True)

# HDAM_EU_nuts3 = Hydropower_modeling_nuts3[Hydropower_modeling_nuts3["type"]=="HDAM"]
# HDAM_EU_nuts3 = nuts[nuts["LEVL_CODE"]==3].merge(
#     HDAM_EU_nuts3,
#     on="NUTS_ID",
#     how="left")

# plt.figure(figsize=(8,8))
# HDAM_EU_nuts3.plot(
#     column="storage_capacity_MWh",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("Storage Capacity (MWh) per NUTS3")
# plt.show()

# # comparison plots
# HDAM_NO_nuts3 = HDAM_EU_nuts3[HDAM_EU_nuts3["country_code"]=="NO"]

# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="d2e [MWh/m3]",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My regression data: summed d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()

# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="d2e_estimate",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My estimated data: summed d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()

# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="d2e [MWh/m3]_mean",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My regression data: mean d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()

# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="d2e_estimate_mean",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My estimated data: mean d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()

# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="scaled_capacity_MW",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My estimated data: scaled capacity [MW] per Norwegian NUTS3")
# plt.show()
# plt.figure(figsize=(8,8))
# HDAM_NO_nuts3.plot(
#     column="installed_capacity_MW",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My estimated data: installed capacity [MW] per Norwegian NUTS3")
# plt.show()