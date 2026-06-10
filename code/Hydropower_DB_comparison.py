# -*- coding: utf-8 -*-
"""
Created on Fri Jun  5 11:34:12 2026

@author: farkg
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

country_codes = {
    "CH": "Switzerland",
    "IT": "Italy",
    "FR": "France",
    "SK": "Slovakia",
    "DE": "Germany",
    "ES": "Spain",
    "AT": "Austria",
    "SI": "Slovenia",
    "SE": "Sweden",
    "UK": "United Kingdom",
    "FI": "Finland",
    "EL": "Greece",
    "RO": "Romania",
    "AL": "Albania",
    "BG": "Bulgaria",
    "HR": "Croatia",
    "PT": "Portugal",
    "MK": "Macedonia",
    "RS": "Serbia",
    "CZ": "Czech Republic",
    "ME": "Montenegro",
    "BA": "Bosnia and Herzegovina",
    "HU": "Hungary",
    "IE": "Ireland",
    "PL": "Poland",
    "BE": "Belgium",
    "LV": "Latvia",
    "LT": "Lithuania",
    "XK": "Kosovo",
    "NO": "Norway",
}

country_names_to_code = {v: k for k, v in country_codes.items()}

def country_code_to_country_name(code, country_codes=country_codes):
    return country_codes[code]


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

JRC_DB = pd.read_csv("../inputs/jrc-hydro-power-plant-database.csv")
country_code_list = JRC_DB["country_code"].unique().tolist()
country_name_list = [country_code_to_country_name(country_code) for country_code in country_code_list]
JRC_ror = JRC_DB[JRC_DB["type"] == "HROR"]
JRC_dam = JRC_DB[JRC_DB["type"] == "HDAM"]
JRC_phs = JRC_DB[JRC_DB["type"] == "HPHS"]
GHR_DB = pd.read_csv(r"C:\_ETH\MSc\Masterthesis\data\hydro\GloHydroRes\GloHydroRes_vs1.csv")
GHR_DB = GHR_DB.rename(columns={"plant_lat": "lat", "plant_lon": "lon"})
GHR_DB_EU = GHR_DB[GHR_DB["country"].isin(country_name_list)]
GHR_DB_EU["country_code"] = (GHR_DB_EU["country"].map(country_names_to_code))

GHR_EU_ror = GHR_DB_EU[GHR_DB_EU["plant_type"] == "ROR"]
GHR_EU_can = GHR_DB_EU[GHR_DB_EU["plant_type"] == "Canal"]
GHR_EU_dam = GHR_DB_EU[GHR_DB_EU["plant_type"] == "STO"]
GHR_EU_phs = GHR_DB_EU[GHR_DB_EU["plant_type"] == "PS"]
GHR_EU_nan = GHR_DB_EU[GHR_DB_EU["plant_type"].isna()]

JRC_ror_P = JRC_ror["installed_capacity_MW"].sum()
JRC_dam_P = JRC_dam["installed_capacity_MW"].sum()
JRC_phs_P = JRC_phs["installed_capacity_MW"].sum()
GHR_EU_ror_P = GHR_EU_ror["capacity_mw"].sum()
GHR_EU_can_P = GHR_EU_can["capacity_mw"].sum()
GHR_EU_dam_P = GHR_EU_dam["capacity_mw"].sum()
GHR_EU_phs_P = GHR_EU_phs["capacity_mw"].sum()
GHR_EU_nan_P = GHR_EU_nan["capacity_mw"].sum()


print(f"HDAM comparison - JRC has: {JRC_dam.shape[0]} - GHR_EU has: {GHR_EU_dam.shape[0]}")
print(f"HPHS comparison - JRC has: {JRC_phs.shape[0]} - GHR_EU has: {GHR_EU_phs.shape[0]}")
print(f"HROR comparison - JRC has: {JRC_ror.shape[0]} - GHR_EU has: {GHR_EU_ror.shape[0]} and Canals: {GHR_EU_can.shape[0]} - GHR_EU also has: {GHR_EU_nan.shape[0]} nan type plants")

print(f"HDAM Power comparison - JRC has: {JRC_dam_P} - GHR_EU has: {GHR_EU_dam_P}")
print(f"HPHS Power comparison - JRC has: {JRC_phs_P} - GHR_EU has: {GHR_EU_phs_P}")
print(f"HROR Power comparison - JRC has: {JRC_ror_P} - GHR_EU has: {GHR_EU_ror_P} and Canals: {GHR_EU_can_P} - GHR_EU also has: {GHR_EU_nan_P} nan type plants")


# nuts shapes
nuts = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2024_4326.gpkg")
nuts16 = gpd.read_file(r"C:\_ETH\MSc\Masterthesis\data\NUTS_RG_10M_2016_4326.gpkg")
nutsUK = nuts16[nuts16["CNTR_CODE"]=="UK"]
nuts = gpd.pd.concat([nuts, nutsUK])

GHR_plant_to_nuts = get_plant_to_nuts3(GHR_DB_EU, nuts)
GHR_DB_EU["NUTS_ID"] = GHR_plant_to_nuts
GHR_DB_EU["NUTS2_ID"] = GHR_DB_EU["NUTS_ID"].str[:4] 
GHR_DB_EU["NUTS1_ID"] = GHR_DB_EU["NUTS_ID"].str[:3] 
GHR_DB_EU["NUTS0_ID"] = GHR_DB_EU["NUTS_ID"].str[:2]

GHR_DB_EU_nuts3 = aggregate_to_nuts(GHR_DB_EU, nuts, "plant_type")
# get mean values for d2e as estimate of regional distribution
GHR_DB_EU_nuts3 = add_mean_columns(GHR_DB_EU_nuts3,["head_m"])

STO_EU_nuts3 = GHR_DB_EU_nuts3[GHR_DB_EU_nuts3["plant_type"]=="STO"]
STO_EU_nuts3 = nuts[nuts["LEVL_CODE"]==3].merge(
    STO_EU_nuts3,
    on="NUTS_ID",
    how="left")

plt.figure(figsize=(8,8))
STO_EU_nuts3.plot(
    column="head_m",
    legend=True,
    edgecolor="black",
    cmap="viridis",
)
plt.title("head (m) per NUTS3")
plt.show()

rho=1000
g=9.81
STO_NO_nuts3 = STO_EU_nuts3[STO_EU_nuts3["country_code"]=="NO"]
STO_NO_nuts3["d2e"] = STO_NO_nuts3["head_m"]*rho*g/(3600*1000000)
STO_NO_nuts3["mean_d2e"] = STO_NO_nuts3["head_m_mean"]*rho*g/(3600*1000000)

my_estimates_NO = pd.read_csv("../output/Hydropower_modeling_nuts3.csv")
my_estimates_NO = my_estimates_NO[my_estimates_NO["country_code"]=="NO"]
my_estimates_NO = my_estimates_NO[my_estimates_NO["type"]=="HDAM"]

plt.figure(figsize=(8,8))
STO_NO_nuts3.plot(
    column="d2e",
    legend=True,
    edgecolor="black",
    cmap="viridis",
)
plt.title("GHR data: summed d2e [MWh/m3] (head*rho*g) per Norwegian NUTS3")
plt.show()

plt.figure(figsize=(8,8))
STO_NO_nuts3.plot(
    column="mean_d2e",
    legend=True,
    edgecolor="black",
    cmap="viridis",
)
plt.title("GHR data: mean d2e [MWh/m3] (head*rho*g) per Norwegian NUTS3")
plt.show()

plt.figure(figsize=(8,8))
STO_NO_nuts3.plot(
    column="capacity_mw",
    legend=True,
    edgecolor="black",
    cmap="viridis",
)
plt.title("GHR data: power cpacity [MW] per Norwegian NUTS3")
plt.show()

# plt.figure(figsize=(8,8))
# my_estimates_NO.plot(
#     column="d2e [MWh/m3]",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My regression data: summed d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()

# plt.figure(figsize=(8,8))
# my_estimates_NO.plot(
#     column="d2e_estimate",
#     legend=True,
#     edgecolor="black",
#     cmap="viridis",
# )
# plt.title("My estimated data: summed d2e [MWh/m3] per Norwegian NUTS3")
# plt.show()