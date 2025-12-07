#ifndef RANDOM_GEN_H
#define RANDOM_GEN_H
#include <vector>
#include <random>
#include <algorithm>
#include <iterator>
#include <vector>
#include <stddef.h>

extern std::mt19937 mersenne_engine;

template<typename Scalar>
std::vector<Scalar> generate_random_vector(size_t size, Scalar min_v, Scalar max_v) {
    std::uniform_real_distribution<Scalar> dist {min_v, max_v};
    
    auto gen = [&](){
                   return dist(mersenne_engine);
               };

    std::vector<Scalar> vec(size);
    std::generate(vec.begin(), vec.end(), gen);
    return vec;
}


#endif