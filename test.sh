#!/bin/bash

set -e

DIR=build_test
# Tesla V100S
CUDA_ARCHITECTURES=70
# Tesla k40m
#CUDA_ARCHITECTURES=35
# RTX 3060
#CUDA_ARCHITECTURES=86
OUT=stats.txt
rm -rf $OUT

compile() {
    N=$1
    cmake -S . -B $DIR -DCMAKE_BUILD_TYPE=Release -DKERNEL_ITER=$N -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES
    cmake --build $DIR
    $DIR/cuda_cpp | tee -a $OUT
}

N=5
#while [[ "$N" -le "100"  ]]
for N in {1,2,3,4,5,10,15,20,25,30,40,50,60,70,80,90,100,120,140,160,180,200,250,500,1000}
do
    echo "execute $N"
    compile $N
    #N=$((N+5))
done
