# stencils, the Game of Life experiment runner. It is a project of its own: the scripts next to this file configure
# it into build/ in this directory.
cmake_minimum_required(VERSION 3.21)
project(stencils LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src)
