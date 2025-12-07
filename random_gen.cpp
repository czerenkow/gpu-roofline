#include "random_gen.h"
#include <random>
#include <algorithm>
#include <iterator>
#include <vector>
#include <stddef.h>

// First create an instance of an engine.
std::random_device rnd_device;
// Specify the engine and distribution.
std::mt19937 mersenne_engine {rnd_device()};  // Generates random integers



std::vector<double> generate_random_vector(size_t size, double min_v, double max_v) {
    std::uniform_real_distribution<double> dist {min_v, max_v};
    
    auto gen = [&](){
                   return dist(mersenne_engine);
               };

    std::vector<double> vec(size);
    std::generate(vec.begin(), vec.end(), gen);
    return vec;
}
