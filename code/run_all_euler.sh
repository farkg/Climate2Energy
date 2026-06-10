#!/bin/bash
# Exit immediately if a command exits with an error status
set -e

# 1. Load Euler base modules required for Python execution
module load stack/2024-06  
module load python/3.11.6

# 2. Create the logs directory if it doesn't exist
mkdir -p ../logs

echo "========================================================"
echo "Starting Euler Simulation Pipeline (Scenario: SSP370 Only)"
echo "========================================================"

# loops over realizations
for bc_realization in A B C
do
    # ------------------------------------------------------------------
    # BIAS CORRECTION PREPARATION (don't execute BC - add already bias corrected data to euler directly)
    # ------------------------------------------------------------------
    # source $HOME/venvs/CESM2energy/bin/activate
    # python compute_bias_correction_prep.py ${bc_realization}
    
    # loop over SSP370 scenario - we skip the others
    for scenario in SSP370
    do
        for realization in A B C
        do
            identifier=${scenario}_${realization}_${bc_realization}
            timestamp=$(date +%Y_%m_%d_%H)
            
            echo "Processing realization profile: ${identifier}..."

            # ------------------------------------------------------------------
            # BIAS CORRECTION (don't execute BC - add already bias corrected data to euler directly)
            # ------------------------------------------------------------------
            # source $HOME/venvs/CESM2energy/bin/activate
            # python compute_bias_correction.py ${scenario} ${realization} ${bc_realization} \
            #     | tee ../logs/compute_bias_correction_log_${timestamp}_${identifier}.txt

            # ------------------------------------------------------------------
            # GENERATION (Wind & PV) - Uses CESM2energy env
            # ------------------------------------------------------------------
            source $HOME/venvs/CESM2energy/bin/activate
            
            echo "Running Wind Generation..."
            python compute_generation.py ${scenario} ${realization} ${bc_realization} Wind \
                | tee ../logs/compute_generation_wind_log_${timestamp}_${identifier}.txt
            
            echo "Running PV Generation..."
            python compute_generation.py ${scenario} ${realization} ${bc_realization} PV \
                | tee ../logs/compute_generation_PV_log_${timestamp}_${identifier}.txt
            
            # ------------------------------------------------------------------
            # STEP 4: DEMAND - Uses demand_ninja env
            # ------------------------------------------------------------------
            #source $HOME/venvs/demand_ninja/bin/activate
            
            #echo "Running Demand Computations..."
            #python compute_demand.py ${scenario} ${realization} ${bc_realization} \
            #    | tee ../logs/compute_demand_log_${timestamp}_${identifier}.txt

            # ------------------------------------------------------------------
            # STEP 5: HYDRO (Currently Disabled)
            # ------------------------------------------------------------------
            # source $HOME/venvs/hydro/bin/activate
            # echo "Running Hydro Computations..."
            # python compute_hydro.py ${scenario} ${realization} ${bc_realization} \
            #     | tee ../logs/compute_hydro_log_${timestamp}_${identifier}.txt

        done
    done
done

echo "========================================================"
echo "Pipeline execution finished successfully!"
echo "========================================================"