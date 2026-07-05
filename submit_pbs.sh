#!/bin/bash -l
#PBS -A UMCP0028
#PBS -N landfast
#PBS -o logs/landfast.log
#PBS -e logs/landfast.log
#PBS -l walltime=23:59:00
#PBS -q casper
#PBS -l select=1:ncpus=1:ngpus=1
#PBS -l gpu_type=a100
#PBS -M tchor@umd.edu
#PBS -m ae
#PBS -r n

# Clear the environment from any previously loaded modules
module li
module --force purge
module load ncarenv/23.10
module load cuda
module li

#/glade/u/apps/ch/opt/usr/bin/dumpenv # Dumps environment (for debugging with CISL support)

export JULIA_DEPOT_PATH="/glade/work/tomasc/.julia"
echo $CUDA_VISIBLE_DEVICES

# Coastal landfast LES: 3 m × 0.3 m target resolution (aspect=10, dz=0.3), ~1 week run.
time /glade/u/home/tomasc/bin/julia-1.10.9/bin/julia --project --pkgimages=no landfast.jl \
    --aspect=10 --dz=0.3 --stop_time=7 --simname=landfast 2>&1 | tee logs/landfast.out

qstat -f $PBS_JOBID >> logs/landfast.log
qstat -f $PBS_JOBID >> logs/landfast.out
