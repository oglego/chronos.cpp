cmake_minimum_required(VERSION 3.14)
project(chronos_cpp C CXX)
set(CMAKE_CXX_STANDARD 17)

include(FetchContent)
FetchContent_Declare(ggml
    GIT_REPOSITORY https://github.com/ggml-org/ggml
    GIT_TAG d314a447da2df37401c19a97b6fa07d287fcf0ca)
FetchContent_MakeAvailable(ggml)

add_executable(chronos src/main.cpp)
target_link_libraries(chronos PRIVATE ggml)
