cmake_minimum_required(VERSION 3.16)
project(PIF CXX)

# C++17 + fast release flags
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native -ffast-math")

# Find OpenMP for the parallel build
find_package(OpenMP QUIET)

# --- executables (each source is its own program) ---
add_executable(pif_seq  src/pif_seq.cpp)
add_executable(pif_par  src/pif_par.cpp)
add_executable(pif_conc src/pif_conc.cpp)

# Link OpenMP only to the parallel version
if (OpenMP_CXX_FOUND)
  target_link_libraries(pif_par PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(pif_par PUBLIC -DHAVE_OPENMP=1)
else()
  message(WARNING "OpenMP not found. pif_par will still build, but without parallel speedup.")
endif()

